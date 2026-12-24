"""
From a city name to finished videos: a vertical short, and a longer drive for the game on the site.

The stages run in order of cost: finding a road with good pictures takes only free searches, so it
comes first and nothing is spent on clues, voices or downloads for a city that turns out to have no
pictures. Every stage saves its result, so a build that fails can be continued instead of started over.
"""
import hashlib
import json
import logging
import os
import random
import re
import time
from collections import OrderedDict
from contextlib import contextmanager

import numpy as np
import requests

from quiz import audio, clues, facts, short
from quiz.camera import Drive
from quiz.destinations import lookup, pick_random
from quiz.geo import Route, offset
from quiz.imagery import ImageryError, PictureFolder, Shot, choose_provider, credit_for
from quiz.render import render_drive, save_stills
from quiz.store import exclusive
from quiz.voice import Line, OwnVoice, Take, choose_voice, record

log = logging.getLogger(__name__)

MUSIC = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static", "music.mp3")

START_DISTANCE = 9_000.0  # metres from the destination, as the crow flies
GOOD_ENOUGH = 0.8  # of 1, see `Provider.plan`. Above this, no other roads are tried
LONGEST_DETOUR = 45_000.0  # a longer route goes around a bay or a mountain and arrives by motorway

# Name shown to the admin, and share of the total time.
STAGES = {
    "route": ("Finding a road with good pictures", 20), "script": ("Writing the script", 25), "voice": ("Recording the host", 12),
    "pictures": ("Collecting pictures", 30), "short": ("Making the short", 80), "video": ("Rendering the drive for the site", 70),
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


def find_drive(destination, provider, tries=8):
    """
    A road into the city that has pictures along the way: (route, shots), or None.

    Starts are tried in all directions around the city. The first road that is good enough wins,
    and otherwise the best one.
    """
    best, best_mark, turn, trouble = None, 0.0, random.uniform(0, 360), None
    for bearing in random.sample(range(tries), tries):
        start = offset(destination.point, turn + bearing * 360 / tries, START_DISTANCE)
        try:
            route = provider.find_route(start, destination.point)
        except requests.RequestException as error:
            log.warning("No route from %.4f,%.4f: %s", *start, type(error).__name__)
            trouble = error
            continue
        if route is None or not 2_500 < route.length < LONGEST_DETOUR:
            continue
        shots, mark = provider.plan(route, destination.point, destination.height)
        log.info("Route of %.1f km from %.4f,%.4f gets %.0f of 100", route.length / 1000, *start, mark * 100)
        if shots and mark > best_mark:
            best, best_mark = (route, shots), mark
        if best_mark >= GOOD_ENOUGH:
            break
    if trouble and not best:
        raise BuildError("The route planner did not answer. Try again later") from trouble
    return best


class Build:
    """One quiz on its way to becoming playable."""

    def __init__(self, store, quiz=None, source="auto", voice="auto", folder=None, credit="", stages=(), report=None,
                 retake=False, own_voice=None):
        """
        :param source: where pictures come from, see `choose_provider`
        :param folder: use the pictures in this folder instead
        :param stages: the stages that will be run, for working out the progress
        :param report: called with (stage, progress from 0 to 1, message)
        :param retake: record the host again, also lines that were recorded before
        :param own_voice: folder with your own recordings, see `OwnVoice`
        """
        self.store, self.quiz = store, quiz
        self.provider = PictureFolder(folder, credit) if folder else None
        self.credit, self.own = credit, OwnVoice(own_voice) if own_voice else None
        self.source, self.voice_name, self.retake = source, voice, retake
        self.plan = list(stages) or list(STAGES)
        self.report = report or (lambda stage, progress, message: None)
        self._voice = None

    @property
    def demo(self):
        return self.source == "demo"

    @property
    def voice(self):
        if self._voice is None:
            # Unless told otherwise, a quiz keeps the voice it was first recorded with.
            name = self.voice_name if self.voice_name != "auto" else "silent" if self.demo else self.quiz.voice
            name = "auto" if name in ("", "own") else name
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
        """Choose a city, unless one is given, and a road into it that has pictures."""
        self._tell("route")
        self.provider = self.provider or choose_provider(self.source)
        if self.quiz:
            city, city_tries = self.quiz.destination.name, 1
        elif city:
            city_tries = 1
        for attempt in range(city_tries):
            destination = self.quiz.destination if self.quiz else \
                lookup(city) if city else self._random_city()
            self._tell("route", attempt / city_tries, f"Finding a road into {destination.name}")
            if self.provider.needs_route:
                found = find_drive(destination, self.provider)
            else:
                found = None, self.provider.plan(None)[0]
            if found:
                break
            log.warning("No street pictures on the way into %s", destination.name)
        else:
            raise BuildError(f"There are not enough street pictures on the roads into {city}" if city
                             else "None of the cities tried had enough street pictures")
        route, shots = found
        self.quiz = self.quiz or self.store.create(destination)
        self.quiz.source, self.quiz.credit = self.provider.name, self.credit
        self.quiz.shots = [shot.to_dict() for shot in shots]
        self.quiz.distance_m = 0
        self.quiz.route = []
        if route:
            driven = route.tail(route.length - min(shot.along for shot in shots))
            self.quiz.distance_m = round(driven.length)
            self.quiz.route = [[round(c, 6) for c in point] for point in driven.points]
        self._checkpoint()

    def _random_city(self):
        recent = self.store.recent_cities()
        if self.demo:
            # The demo is more fun with a city that has a script written by hand.
            known = [city for city in clues.examples() if city not in recent[-3:]]
            return lookup(random.choice(known))
        return pick_random(recent)

    def _write(self):
        place = self.quiz.destination
        if self.demo:
            return clues.demo_script(place), [], ""
        article = facts.look_up(place)
        script, doubts = clues.write_script(place, facts=article)
        if article is None:
            doubts = ["Wikipedia could not be reached, so nobody has checked the facts.", *doubts]
        return script, doubts, article.url if article else ""

    def _keep_short(self, script, doubts, article):
        self.quiz.short = {**script.short.model_dump(), "doubts": doubts, "article": article}

    def script(self):
        self._tell("script")
        script, doubts, article = self._write()
        self.quiz.clues = [clue.model_dump() for clue in script.clues]
        self.quiz.intro = {"text": clues.INTRO}
        self._keep_short(script, doubts, article)
        self._checkpoint()

    def _game_lines(self):
        return [Line("game-0", self.quiz.intro["text"]), *(Line(f"game-{n}", c["text"]) for n, c in enumerate(self.quiz.clues, 1))]

    def lines(self):
        """Everything the host says, for both videos."""
        return [*(short.lines(self.quiz) if self.quiz.short else ()), *self._game_lines()]

    def _takes(self, lines, retake=False):
        """
        Recordings by name of the line. Those of an earlier attempt are used again, unless `retake` is set.

        A line whose text has changed gets a new recording, and only that line.
        """
        folder = self.quiz.file("audio")
        folder.mkdir(exist_ok=True)

        def file_for(line):
            return folder / f"{line.name}-{hashlib.sha1(line.text.encode()).hexdigest()[:10]}.wav"

        missing = [line for line in lines if retake or not file_for(line).with_suffix(".json").exists()]
        if self.own:
            # The game may keep the other voice, if there are no recordings for it.
            mine = [line for line in missing if self.own.file_for(line) or not line.name.startswith("game-")]
            jobs = [(self.own, mine), (None, [line for line in missing if line not in mine])]
        else:
            jobs = [(None, missing)]
        for voice, wanted in jobs:
            if not wanted:
                continue
            for line, take in zip(wanted, record(voice or self.voice, wanted)):
                audio.write_wav(take.samples, file_for(line))
                file_for(line).with_suffix(".json").write_text(json.dumps(take.words), encoding="utf-8")
        return OrderedDict((line.name, Take(audio.decode(file_for(line)), json.loads(
            file_for(line).with_suffix(".json").read_text(encoding="utf-8")))) for line in lines)

    def record_voice(self):
        self._tell("voice")
        takes = self._takes(self.lines(), self.retake)
        clips = [take.samples for name, take in takes.items() if name.startswith("game-")]
        self.quiz.voice = "own" if self.own else self.voice.name
        self._tell("voice", 0.8)
        # The long silence at the end is the player's last chance.
        track, marks = audio.lay_out(clips, [1.0] + [1.4] * (len(clips) - 2) + [5.0])
        self.quiz.duration = round(len(track) / audio.RATE, 3)
        raw = self.quiz.file("audio") / "game-host.wav"
        audio.write_wav(track, raw)
        audio.mix(raw, MUSIC if os.path.exists(MUSIC) else None, self.quiz.file("audio") / "game.wav", self.quiz.duration)
        for line, (start, end) in zip([self.quiz.intro, *self.quiz.clues], marks):
            line.update(start=start, end=end)
        self._checkpoint()

    def pictures(self):
        self._tell("pictures")
        self.provider = self.provider or choose_provider(self.quiz.source or self.source)
        shots = [Shot.from_dict(shot) for shot in self.quiz.shots]
        if self.quiz.has_pictures and self.provider.needs_route and self.quiz.route:
            # They were collected before, so somebody wants other ones.
            place = self.quiz.destination
            shots, _ = self.provider.plan(Route(self.quiz.route), place.point, place.height)
        if not shots:
            raise BuildError("No pictures found along this road. Take another one")
        folder = self.quiz.file("frames")
        shots = self.provider.download(shots, folder, lambda done, total: self._tell(
            "pictures", done / total, f"Collecting pictures, {done} of {total}"))
        self.quiz.shots = [shot.to_dict() for shot in shots]
        wanted = {shot.file for shot in shots}
        for file in folder.iterdir():
            if file.name not in wanted:
                file.unlink()
        self._checkpoint()

    def _drive(self, shots, times):
        """A drive through these shots, and the credit for each of its scenes."""
        if not self.quiz.has_pictures or not self.quiz.file("frames").is_dir():
            raise BuildError("There are no pictures to make a video from. Collect them first")
        credits = OrderedDict((shot.scene, credit_for(shot)) for shot in shots)
        return Drive(shots, self.quiz.file("frames"), times), list(credits.values())

    def short(self):
        """The vertical video for TikTok, Reels and Shorts."""
        self._tell("short")
        if not self.quiz.short:  # made before there was a script for it
            self._keep_short(*self._write())
        takes = self._takes(short.lines(self.quiz))
        plan = short.Timeline.plan(takes)
        shots, count = short.pick_scenes([Shot.from_dict(shot) for shot in self.quiz.shots])
        self._tell("short", 0.05)
        drive, credits = self._drive(shots, plan.scenes(count))
        short.render(drive, self.quiz, takes, plan, credits,
                     progress=lambda done, total: self._tell("short", 0.15 + 0.85 * done / total))
        self.quiz.short["seconds"] = plan.seconds
        self.quiz.save()

    def video(self):
        """The drive for the game on the site."""
        self._tell("video")
        sound = self.quiz.file("audio") / "game.wav"
        if not sound.exists():
            self.record_voice()
        shots = [Shot.from_dict(shot) for shot in self.quiz.shots]
        count = len({shot.scene for shot in shots})
        # A new scene starts with a clue, and the last one is for the arrival.
        starts = [0.0, *(clue["start"] - 0.4 for clue in self.quiz.clues), self.quiz.clues[-1]["end"] + 0.6]
        starts = [starts[i] for i in np.unique(np.linspace(0, len(starts) - 1, count).round().astype(int))] if count > 1 else [0.0]
        drive, credits = self._drive(shots, list(zip(starts, [*starts[1:], self.quiz.duration])))
        render_drive(drive, sound, self.quiz.file("quiz.mp4"), credits,
                     progress=lambda done, total: self._tell("video", done / total))
        save_stills(drive, str(self.quiz.folder))
        self.quiz.save()

    def run(self, city=None):
        """Run every planned stage in order and return the quiz."""
        for stage in STAGES:
            if stage not in self.plan:
                continue
            if stage == "route":
                self.route(city)
            else:
                {"script": self.script, "voice": self.record_voice, "pictures": self.pictures,
                 "short": self.short, "video": self.video}[stage]()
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


EDITABLE = {"hook": 120, "payoff": 200, "title": 90, "caption": 400}


def edit_short(quiz, form):
    """
    Change the script of the short by hand.

    :param form: texts by name: hook, payoff, title, caption, hashtags, clue-1, tag-1, ...
    :return: whether the video has to be made again, because something that is heard or seen in it has changed
    """
    before = json.loads(json.dumps(quiz.short))
    after = json.loads(json.dumps(quiz.short))
    for name, most in EDITABLE.items():
        after[name] = " ".join(form.get(name, before[name]).split())[:most]
    for n, clue in enumerate(after["clues"], 1):
        clue["text"] = " ".join(form.get(f"clue-{n}", clue["text"]).split())[:200]
        clue["tag"] = " ".join(form.get(f"tag-{n}", clue["tag"]).split())[:40]
    if "hashtags" in form:
        after["hashtags"] = [tag for tag in re.split(r"[\s,#]+", form["hashtags"]) if tag][:8]
    problems = clues.short_problems(clues.Short(**after), quiz.destination)
    if problems:
        raise BuildError(" ".join(problems))
    quiz.short = after
    quiz.save()

    def seen(script):
        return script["hook"], script["payoff"], [(clue["text"], clue["tag"]) for clue in script["clues"]]
    return seen(before) != seen(after)


def drop_pictures(quiz, files):
    """Take pictures out of a drive, for instance ones that show a tunnel wall or a lorry."""
    remaining = [shot for shot in quiz.shots if shot["file"] not in set(files)]
    if len(remaining) < 10:
        raise BuildError("A drive needs at least ten pictures")
    quiz.shots = remaining
    quiz.save()


__all__ = ["Build", "BuildError", "Busy", "ImageryError", "STAGES", "build_lock", "drop_pictures",
           "edit_short", "is_busy", "without_secrets"]
