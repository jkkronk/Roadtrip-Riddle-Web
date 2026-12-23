"""
From a city name to a finished video.

The stages run in order of cost: finding a route with good pictures takes a few route
requests and otherwise free lookups, so it comes first and nothing is spent on clues,
voices or pictures for a city that turns out to have no street coverage. Every stage saves its result, so a build that fails
can be continued instead of started over.
"""
import hashlib
import logging
import os
import random
import re
import time
from contextlib import contextmanager

from quiz import audio, clues
from quiz.destinations import lookup, pick_random
from quiz.geo import Route, approach_distances, offset
from quiz.imagery import ImageryError, PictureFolder, Shot, choose_provider
from quiz.render import Drive, render_drive, save_stills
from quiz.social import render_social
from quiz.store import exclusive
from quiz.voice import choose_voice, record

log = logging.getLogger(__name__)

MUSIC = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static", "music.mp3")

SECONDS_PER_PICTURE = 0.5
START_DISTANCE = 9_000.0  # metres from the destination, as the crow flies
LONGEST_DETOUR = 45_000.0  # a longer route goes around a bay or a mountain and arrives by motorway
GOOD_COVERAGE, ACCEPTABLE_COVERAGE = 0.85, 0.5

# Name shown to the admin, and share of the total time.
STAGES = {
    "route": ("Finding a road in", 6), "script": ("Writing the clues", 8), "voice": ("Recording the host", 10),
    "pictures": ("Collecting pictures", 24), "video": ("Rendering the drive", 40), "social": ("Rendering the vertical cut", 60),
}


class BuildError(RuntimeError):
    """A build stopped for a reason that is worth telling the admin."""


class Busy(BuildError):
    """Another build is running."""


@contextmanager
def build_lock(store, patience=1.0):
    """
    Allow one build at a time.

    :param patience: seconds to keep trying, because `is_busy` holds the lock for an instant too
    """
    give_up = time.monotonic() + patience
    while True:
        lock = exclusive(store.root / "build.lock", wait=False)
        try:
            lock.__enter__()
            break
        except BlockingIOError:
            if time.monotonic() >= give_up:
                raise Busy("Another quiz is being built right now") from None
            time.sleep(0.05)
    try:
        yield
    finally:
        lock.__exit__(None, None, None)


def is_busy(store):
    try:
        with build_lock(store, patience=0):
            return False
    except Busy:
        return True


def without_secrets(message):
    """Error messages from HTTP libraries quote the whole URL, API key included."""
    return re.sub(r"((?:key|token|signature)=)[^&\s'\")]+", r"\1***", str(message), flags=re.I)


def coverage(shots, asked):
    """Share of the wanted places that have a picture of their own."""
    return len({(s.lat, s.lng) for s in shots}) / max(1, asked)


def find_drive(destination, provider, tries=8):
    """
    A route into the city that has pictures along the way, or None.

    Starts are tried in all directions around the city. The first route with good
    coverage wins; otherwise the best of the acceptable ones.
    """
    best, best_share, turn = None, 0.0, random.uniform(0, 360)
    for bearing in random.sample(range(tries), tries):
        start = offset(destination.point, turn + bearing * 360 / tries, START_DISTANCE)
        route = provider.find_route(start, destination.point)
        if route is None or not 2_500 < route.length < LONGEST_DETOUR:
            continue
        probe = approach_distances(route.length, 40, cruise_step=150, arrive_step=60)
        share = coverage(provider.scout(route, probe), len(probe))
        log.info("Route of %.1f km from %.4f,%.4f has %.0f%% coverage", route.length / 1000, *start, share * 100)
        if share > best_share:
            best, best_share = route, share
        if share >= GOOD_COVERAGE:
            break
    return best if best_share >= ACCEPTABLE_COVERAGE else None


class Build:
    """One quiz on its way to becoming playable."""

    def __init__(self, store, quiz=None, source="auto", voice="auto", folder=None, credit="", stages=(), report=None,
                 retake=False):
        """
        :param source: where pictures come from, see `choose_provider`
        :param folder: use the pictures in this folder instead
        :param stages: the stages that will be run, for working out the progress
        :param report: called with (stage, progress from 0 to 1, message)
        :param retake: record the host again, also lines that were recorded before
        """
        self.store, self.quiz = store, quiz
        self.provider = PictureFolder(folder, credit) if folder else None
        self.source, self.voice_name, self.retake = source, voice, retake
        self.plan = list(stages) or [s for s in STAGES if s != "social"]
        self.report = report or (lambda stage, progress, message: None)
        self._route = None
        self._voice = None

    @property
    def demo(self):
        return self.source == "demo"

    @property
    def voice(self):
        if self._voice is None:
            # Unless told otherwise, a quiz keeps the voice it was first recorded with.
            name = self.voice_name if self.voice_name != "auto" else "silent" if self.demo else self.quiz.voice or "auto"
            self._voice = choose_voice(name)
        return self._voice

    def _tell(self, stage, part=0.0, message=None):
        total = sum(STAGES[s][1] for s in self.plan)
        before = sum(STAGES[s][1] for s in self.plan[:self.plan.index(stage)]) if stage in self.plan else 0
        self.report(stage, (before + STAGES[stage][1] * min(1.0, part)) / total, message or STAGES[stage][0])

    def _checkpoint(self):
        """Save progress, unless players are using this quiz: they get the new version once it is complete."""
        if not self.quiz.publish_at:
            self.quiz.save()

    # Stages

    def route(self, city=None, city_tries=6):
        """Choose a city, unless one is given, and a road into it."""
        self._tell("route")
        self.provider = self.provider or choose_provider(self.source)
        if self.quiz:
            city, city_tries = self.quiz.destination.name, 1
        elif city:
            city_tries = 1
        for attempt in range(city_tries):
            destination = self.quiz.destination if self.quiz else \
                lookup(city) if city else pick_random(self.store.recent_cities())
            self._tell("route", attempt / city_tries, f"Finding a road into {destination.name}")
            route = find_drive(destination, self.provider) if self.provider.needs_route else None
            if route or not self.provider.needs_route:
                break
            log.warning("No street pictures on the way into %s", destination.name)
        else:
            raise BuildError(f"There are no street pictures on the roads into {city}" if city
                             else "None of the cities tried had enough street pictures")
        self.quiz = self.quiz or self.store.create(destination)
        self.quiz.source, self.quiz.credit = self.provider.name, self.provider.credit
        self._route = route
        self.quiz.route = [[round(c, 6) for c in point] for point in route.points] if route else []
        self._checkpoint()

    def script(self):
        self._tell("script")
        written = clues.demo_script(self.quiz.destination) if self.demo else clues.write_script(self.quiz.destination)
        self.quiz.clues = [clue.model_dump() for clue in written.clues]
        self.quiz.intro = {"text": clues.INTRO}
        self._checkpoint()

    def _record(self, lines, retake=False):
        """Record lines. Takes from an earlier attempt are used again, unless `retake` is set."""
        folder = self.quiz.file("audio")
        folder.mkdir(exist_ok=True)
        voice = f"{self.voice.name}|{self.voice.model}|{self.voice.voice}"
        files = [folder / f"{hashlib.sha1(f'{voice}|{line}'.encode()).hexdigest()[:14]}.wav" for line in lines]
        missing = [(file, line) for file, line in zip(files, lines) if retake or not file.exists()]
        for (file, _), sound in zip(missing, record(self.voice, [line for _, line in missing])):
            audio.write_wav(sound, file)
        return [audio.decode(file) for file in files]

    def _soundtrack(self, clips, pauses, name):
        track, marks = audio.lay_out(clips, pauses)
        seconds = len(track) / audio.RATE
        raw, mixed = self.quiz.file("audio") / f"{name}-voice.wav", self.quiz.file("audio") / f"{name}.wav"
        audio.write_wav(track, raw)
        audio.mix(raw, MUSIC if os.path.exists(MUSIC) else None, mixed, seconds)
        return mixed, marks, seconds

    def record_voice(self):
        self._tell("voice")
        lines = [self.quiz.intro["text"], *(clue["text"] for clue in self.quiz.clues)]
        clips = self._record(lines, self.retake)
        self.quiz.voice = self.voice.name
        self._tell("voice", 0.8)
        # The long silence at the end is the player's last chance.
        _, marks, seconds = self._soundtrack(clips, [1.0] + [1.4] * (len(clips) - 2) + [5.0], "web")
        self.quiz.duration = round(seconds, 3)
        for line, (start, end) in zip([self.quiz.intro, *self.quiz.clues], marks):
            line.update(start=start, end=end)
        self._checkpoint()

    def pictures(self):
        self._tell("pictures")
        self.provider = self.provider or choose_provider(self.quiz.source or self.source)
        if not self.quiz.duration:
            raise BuildError("The host has to be recorded before pictures are collected")
        if self._route is None and self.quiz.route:
            self._route = Route(self.quiz.route)
        count = max(24, round(self.quiz.duration / SECONDS_PER_PICTURE))
        distances = approach_distances(self._route.length, count) if self._route else list(range(count))
        shots = self.provider.scout(self._route, distances, look_at=self.quiz.destination.point)
        if self._route and coverage(shots, count) < 0.35:
            raise BuildError(f"Only {len(shots)} pictures found where {count} are needed")
        folder = self.quiz.file("frames")
        shots = self.provider.download(shots, folder, lambda done, total: self._tell(
            "pictures", done / total, f"Collecting pictures, {done} of {total}"))
        self.quiz.shots = [shot.to_dict() for shot in shots]
        self.quiz.distance_m = round(shots[-1].along - shots[0].along) if self._route else 0
        if self._route:
            driven = Route(self._route.points).tail(self._route.length - shots[0].along)
            self.quiz.route = [[round(c, 6) for c in p] for p in driven.points]
        wanted = {shot.file for shot in shots}
        for file in folder.iterdir():
            if file.name not in wanted:
                file.unlink()
        self._checkpoint()

    def _drive(self, seconds):
        shots = [Shot.from_dict(shot) for shot in self.quiz.shots]
        if len(shots) < 2 or not self.quiz.file("frames").is_dir():
            raise BuildError("There are no pictures to make a video from. Collect them first")
        return Drive(shots, str(self.quiz.file("frames")), seconds)

    def video(self):
        self._tell("video")
        sound = self.quiz.file("audio") / "web.wav"
        if not sound.exists():
            self.record_voice()
        drive = self._drive(self.quiz.duration)
        render_drive(drive, sound, self.quiz.file("quiz.mp4"), self.quiz.credit,
                     progress=lambda done, total: self._tell("video", done / total))
        save_stills(drive, str(self.quiz.folder))
        self.quiz.save()

    def social(self):
        self._tell("social")
        clips = self._record([self.quiz.intro["text"], *(clue["text"] for clue in self.quiz.clues),
                              f"And the answer is... {self.quiz.destination.name}!"])
        sound, marks, seconds = self._soundtrack(clips, [0.6] + [0.9] * (len(clips) - 3) + [3.6, 2.6], "social")
        render_social(self._drive(seconds), sound, self.quiz.file("social.mp4"),
                      [clue["text"] for clue in self.quiz.clues], marks[1:-1], marks[-1][0], self.quiz.destination,
                      self.quiz.credit, progress=lambda done, total: self._tell("social", done / total))

    def run(self, city=None):
        """Run every planned stage in order and return the quiz."""
        for stage in STAGES:
            if stage not in self.plan:
                continue
            if stage == "route":
                self.route(city)
            else:
                {"script": self.script, "voice": self.record_voice, "pictures": self.pictures,
                 "video": self.video, "social": self.social}[stage]()
        return self.quiz

    def finish(self, publish):
        """
        Publish the quiz and clean up.

        :param publish: 'now', 'next' for the next 05:00 without a quiz, or None to keep it a draft
        """
        if publish and not self.quiz.publish_at:
            self.store.publish(self.quiz, self.store.next_free_slot() if publish == "next" else None)
            self.store.remember_city(self.quiz.destination.name)
        self.store.prune()


def drop_pictures(quiz, files):
    """Take pictures out of a drive, for instance ones that show a tunnel wall or a lorry."""
    remaining = [shot for shot in quiz.shots if shot["file"] not in set(files)]
    if len(remaining) < 10:
        raise BuildError("A drive needs at least ten pictures")
    quiz.shots = remaining
    quiz.save()


__all__ = ["Build", "BuildError", "Busy", "ImageryError", "STAGES", "build_lock", "drop_pictures", "is_busy",
           "without_secrets"]
