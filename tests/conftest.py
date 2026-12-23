"""
Shared fixtures. Nothing here talks to the outside world: API keys are removed and
connections to other machines are refused.
"""
import os
import socket
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# The app reads its settings when it is imported, so they have to be in place before that.
_home = tempfile.TemporaryDirectory(prefix="roadtrip-tests-")
for name in list(os.environ):
    if name.startswith(("OPENAI_", "ELEVENLABS_", "MAPILLARY_", "GOOGLE_", "RR_")) or name in ("SECRET_KEY", "RENDER"):
        del os.environ[name]
os.environ.update(RR_DATA_PATH=_home.name, DATABASE_URL=f"sqlite:///{_home.name}/test.db", FLASK_USER="boss",
                  FLASK_PASSWORD="open sesame", GOOGLE_OAUTH_KEY="test-id", GOOGLE_OAUTH_SECRET="test-secret")

from quiz.destinations import find  # noqa: E402
from quiz.store import Store, utcnow  # noqa: E402


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    connect = socket.socket.connect

    def refuse(self, address):
        if self.family == socket.AF_UNIX or address[0] in ("127.0.0.1", "::1"):
            return connect(self, address)
        raise AssertionError(f"A test tried to reach {address}")

    monkeypatch.setattr(socket.socket, "connect", refuse)


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path)


def make_quiz(store, city="Dublin", publish=None, clues=5, duration=50.0):
    """A quiz with stand-in files, optionally published at a moment."""
    quiz = store.create(find(city))
    quiz.duration = duration
    quiz.clues = [{"text": f"This is clue {n}...", "explanation": f"Explanation {n}.", "start": 2.0 + 9 * (n - 1),
                   "end": 8.0 + 9 * (n - 1)} for n in range(1, clues + 1)]
    quiz.route = [[53.40, -6.40], [53.38, -6.33], [53.36, -6.30], [53.35, -6.26]]
    quiz.distance_m = 11_000
    for name in ("quiz.mp4", "poster.jpg", "halftone.png"):
        quiz.file(name).write_bytes(b"stand-in " + name.encode())
    quiz.save()
    if publish:
        store.publish(quiz, publish if publish is not True else utcnow())
    return quiz


@pytest.fixture
def app():
    import server
    from models import db
    for quiz in server.store.all():
        server.store.delete(quiz)
    (server.store.root / "history.json").unlink(missing_ok=True)
    (server.store.root / "job.json").unlink(missing_ok=True)
    server.app.config["TESTING"] = True
    with server.app.app_context():
        for table in reversed(db.metadata.sorted_tables):
            db.session.execute(table.delete())
        db.session.commit()
        yield server.app


@pytest.fixture
def shelf(app):
    """The store that the web app uses."""
    return app.extensions["quiz_store"]


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def clock(monkeypatch):
    """Move the clock of the game: clock(12) makes it twelve seconds later."""
    import game
    now = [1_800_000_000.0]
    monkeypatch.setattr(game.time, "time", lambda: now[0])

    def forward(seconds):
        now[0] += seconds
    return forward


@pytest.fixture
def small_world(monkeypatch):
    """Fewer and smaller pictures and frames, for tests that make whole videos."""
    from quiz import render, short
    from quiz.imagery import DemoRoad
    monkeypatch.setattr(short, "FPS", 6)
    monkeypatch.setattr(render, "FPS", 6)
    monkeypatch.setattr(DemoRoad, "size", (600, 600))
    monkeypatch.setattr(DemoRoad, "pictures", 5)
