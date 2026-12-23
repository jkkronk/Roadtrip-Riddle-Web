"""
Where quizzes live.

Every quiz has its own folder with a manifest (`quiz.json`) next to its video:

    <data>/quizzes/20260114-3f9a1c/quiz.json, short.mp4, quiz.mp4, poster.jpg, frames/...

A quiz is a *draft* until it gets a `publish_at` time. Today's quiz is simply the
newest one whose time has come, so a build can never take the site down, and a week
of quizzes can be made ahead.
"""
import fcntl
import json
import os
import re
import secrets
import shutil
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from quiz.destinations import Destination, find

ROLLOVER = time(5, 0)
ROLLOVER_ZONE = ZoneInfo("Europe/Brussels")
QUIZ_ID = re.compile(r"^\d{8}-[0-9a-f]{6}$")


def data_dir():
    return Path(os.environ.get("RR_DATA_PATH") or "data")


def utcnow():
    return datetime.now(timezone.utc)


def next_rollover(after=None):
    """The next 05:00 in Brussels, when a new destination goes up."""
    local = (after or utcnow()).astimezone(ROLLOVER_ZONE)
    day = local.date() if local.time() < ROLLOVER else local.date() + timedelta(days=1)
    return datetime.combine(day, ROLLOVER, tzinfo=ROLLOVER_ZONE).astimezone(timezone.utc)


def write_json(path, data):
    """Replace a json file in one step, so that nobody ever reads half of it."""
    partial = Path(f"{path}.{os.getpid()}.part")
    partial.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(partial, path)


@contextmanager
def exclusive(path, wait=True):
    """
    Hold a lock file. The system releases the lock when the process ends, however it ends.

    :param wait: wait for the lock, instead of raising BlockingIOError when somebody else has it
    """
    with open(path, "w") as file:
        fcntl.flock(file, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        yield


@dataclass
class Quiz:
    id: str
    folder: Path
    destination: Destination
    created_at: str = ""
    publish_at: str = ""
    # Each clue: text, explanation, and the seconds in the video at which it starts and ends.
    clues: list = field(default_factory=list)
    intro: dict = field(default_factory=dict)
    # Script of the vertical video (hook, clues, payoff, title, caption, hashtags) and `doubts` about it.
    short: dict = field(default_factory=dict)
    duration: float = 0.0
    route: list = field(default_factory=list)
    shots: list = field(default_factory=list)
    distance_m: float = 0.0
    source: str = ""
    credit: str = ""
    voice: str = ""

    def file(self, name):
        return self.folder / name

    def has(self, name):
        return self.file(name).is_file()

    @property
    def published(self):
        return datetime.fromisoformat(self.publish_at) if self.publish_at else None

    @property
    def ready(self):
        return bool(self.duration) and self.has("quiz.mp4")

    @property
    def has_pictures(self):
        """Whether the chosen pictures have been downloaded."""
        return bool(self.shots) and all(shot.get("file") for shot in self.shots)

    @property
    def date(self):
        """The day this quiz belongs to, in the time zone the game runs on."""
        moment = self.published or datetime.fromisoformat(self.created_at)
        return moment.astimezone(ROLLOVER_ZONE).date()

    def save(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        data = {key: getattr(self, key) for key in self.__dataclass_fields__ if key not in ("folder", "destination")}
        write_json(self.file("quiz.json"), {**data, "destination": self.destination.to_dict()})

    @classmethod
    def load(cls, folder):
        data = json.loads((folder / "quiz.json").read_text(encoding="utf-8"))
        data["destination"] = Destination.from_dict(data["destination"])
        return cls(folder=folder, **{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class Store:
    def __init__(self, root=None):
        self.root = Path(root) if root else data_dir()
        self.folder = self.root / "quizzes"
        self.folder.mkdir(parents=True, exist_ok=True)
        self._cache = {}

    def create(self, destination):
        now = utcnow()
        quiz_id = f"{now.astimezone(ROLLOVER_ZONE):%Y%m%d}-{secrets.token_hex(3)}"
        quiz = Quiz(quiz_id, self.folder / quiz_id, destination, created_at=now.isoformat())
        quiz.save()
        return quiz

    def get(self, quiz_id):
        """A quiz by id, or None. Ids come from URLs, so they are checked before touching the disk."""
        if not quiz_id or not QUIZ_ID.match(quiz_id):
            return None
        manifest = self.folder / quiz_id / "quiz.json"
        try:
            stamp = manifest.stat().st_mtime_ns
        except OSError:
            return None
        cached = self._cache.get(quiz_id)
        if not cached or cached[0] != stamp:
            cached = self._cache[quiz_id] = (stamp, Quiz.load(manifest.parent))
        return cached[1]

    def all(self):
        """Every quiz, newest first."""
        quizzes = [self.get(entry.name) for entry in self.folder.iterdir() if entry.is_dir()]
        return sorted((q for q in quizzes if q), key=lambda q: (q.publish_at or q.created_at, q.id), reverse=True)

    def live(self, now=None):
        """Quizzes that players may see, newest first. The first one is today's."""
        now = now or utcnow()
        return [q for q in self.all() if q.publish_at and q.published <= now and q.ready]

    def current(self, now=None):
        live = self.live(now)
        return live[0] if live else None

    def scheduled(self, now=None):
        now = now or utcnow()
        return sorted((q for q in self.all() if q.publish_at and q.published > now), key=lambda q: q.publish_at)

    def drafts(self):
        return [q for q in self.all() if not q.publish_at]

    def publish(self, quiz, when=None):
        """Put a quiz live now, or at a given time."""
        if not quiz.ready:
            raise ValueError("This quiz has no video yet")
        quiz.publish_at = (when or utcnow()).isoformat()
        quiz.save()

    def next_free_slot(self, now=None):
        """The first rollover that has no quiz planned for it."""
        now = now or utcnow()
        taken = {q.published for q in self.scheduled(now)}
        slot = next_rollover(now)
        while slot in taken:
            slot = next_rollover(slot)
        return slot

    def unpublish(self, quiz):
        quiz.publish_at = ""
        quiz.save()

    def delete(self, quiz):
        shutil.rmtree(quiz.folder, ignore_errors=True)
        self._cache.pop(quiz.id, None)

    def prune(self, keep=30, keep_frames=3):
        """Drop old videos, and the collected pictures of all but the latest quizzes, to save disk space."""
        live = self.live()
        for quiz in live[keep:]:
            self.delete(quiz)
        for quiz in live[keep_frames:keep]:
            shutil.rmtree(quiz.file("frames"), ignore_errors=True)
            shutil.rmtree(quiz.file("audio"), ignore_errors=True)
            quiz.file("short-clean.mp4").unlink(missing_ok=True)

    # Cities stay in the history after their quiz is pruned, so that they are not repeated too soon.

    @property
    def _history_file(self):
        return self.root / "history.json"

    def recent_cities(self, count=75):
        try:
            return json.loads(self._history_file.read_text(encoding="utf-8"))[-count:]
        except (OSError, ValueError):
            return []

    def remember_city(self, name):
        write_json(self._history_file, [*self.recent_cities(500), name])

    def import_legacy(self):
        """
        Adopt a quiz made by the first version of the app (`quiz.json` and `quiz.mp4` in the data folder).

        This keeps the site playable between deploying this version and building the first new quiz.
        """
        manifest, video = self.root / "quiz.json", self.root / "quiz.mp4"
        if any(self.folder.iterdir()) or not (manifest.is_file() and video.is_file()):
            return None
        from quiz.audio import duration_of
        old = json.loads(manifest.read_text(encoding="utf-8"))
        name = old["city"].strip()
        quiz = self.create(find(name) or Destination(name=name, lat=0.0, lng=0.0))
        shutil.copy2(video, quiz.file("quiz.mp4"))
        quiz.duration = round(duration_of(video), 3)
        # The old format has no timings. Sharing out the time by the length of each clue comes close.
        lengths = [len(text) for text in old["clues"]]
        clock, speaking = 2.0, max(1.0, quiz.duration - 6.0)
        for text, explanation, length in zip(old["clues"], old["explanations"], lengths):
            span = speaking * length / sum(lengths)
            quiz.clues.append({"text": text, "explanation": explanation,
                               "start": round(clock, 2), "end": round(clock + span, 2)})
            clock += span
        self.publish(quiz, datetime.fromtimestamp(video.stat().st_mtime, timezone.utc))
        self.remember_city(quiz.destination.name)
        return quiz
