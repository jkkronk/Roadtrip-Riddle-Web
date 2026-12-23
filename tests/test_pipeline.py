import multiprocessing

import cv2
import numpy as np
import pytest
from conftest import make_quiz

from quiz import jobs, pipeline
from quiz.__main__ import main, stages_for
from quiz.audio import duration_of
from quiz.destinations import find
from quiz.geo import Route
from quiz.imagery import DemoRoad, Shot
from quiz.pipeline import Build, BuildError, Busy, build_lock, drop_pictures, find_drive, is_busy, without_secrets
from quiz.voice import SilentVoice


class Country(DemoRoad):
    """Roads in all directions, of which a share of the places has a picture."""

    def __init__(self, *shares):
        super().__init__()
        self.shares, self.routes = list(shares), []

    def find_route(self, start, end):
        self.routes.append(DemoRoad.find_route(start, end))
        return self.routes[-1]

    def scout(self, route, distances, look_at=None):
        share = self.shares[len(self.routes) - 1]
        return super().scout(route, distances)[:round(len(distances) * share)]


def test_it_takes_the_first_road_with_good_coverage():
    country = Country(0.2, 0.9, 1.0)
    assert find_drive(find("Dublin"), country) is country.routes[1]


def test_otherwise_the_best_of_the_acceptable_ones():
    country = Country(0.2, 0.6, 0.7, 0.55, 0.1, 0, 0, 0)
    assert find_drive(find("Dublin"), country) is country.routes[2]


def test_a_city_without_pictures_costs_nothing(store, monkeypatch):
    monkeypatch.setattr(pipeline, "choose_provider", lambda name: Country(*[0.1] * 8))
    monkeypatch.setattr(pipeline.clues, "write_script", lambda d: pytest.fail("paid for clues"))
    with pytest.raises(BuildError, match="no street pictures"):
        Build(store).run("Dublin")
    assert store.all() == []


def test_a_road_that_circles_a_bay_is_skipped():
    class Bay(DemoRoad):
        find_route = staticmethod(lambda start, end: Route([start, (start[0] + 1, start[1]), end]))
    assert find_drive(find("Dublin"), Bay()) is None


def _hold(root, ready, leave):
    from quiz.store import Store
    with build_lock(Store(root)):
        ready.set()
        leave.wait(10)


def test_one_build_at_a_time(store):
    context = multiprocessing.get_context("spawn")
    ready, leave = context.Event(), context.Event()
    other = context.Process(target=_hold, args=(store.root, ready, leave))
    other.start()
    assert ready.wait(20)
    assert is_busy(store)
    with pytest.raises(Busy):
        jobs.start(store, "Second", "list")
    leave.set()
    other.join()
    assert not is_busy(store)


def test_a_build_that_died_is_reported(store, monkeypatch):
    jobs.JobStatus(store, "New quiz")
    assert jobs.status(store)["state"] == "running"  # it may still be starting
    data = jobs._status_file(store)
    data.write_text(data.read_text().replace('"updated": "20', '"updated": "19'))
    assert jobs.status(store)["state"] == "failed"


def test_keys_do_not_end_up_in_messages():
    message = without_secrets("GET https://maps.example/x?location=1&key=AIzaSECRET&signature=abc failed")
    assert "SECRET" not in message and "abc" not in message and "location=1" in message


def test_what_is_left_to_do_for_an_interrupted_build(store):
    quiz = make_quiz(store)
    quiz.shots = [{"file": "1.jpg"}]
    assert stages_for(quiz, "rest") == []
    quiz.file("quiz.mp4").unlink()
    assert stages_for(quiz, "rest") == ["video"]
    quiz.clues = []
    assert stages_for(quiz, "rest") == ["script", "video"]
    assert stages_for(make_quiz(store), "script") == ["script", "voice", "pictures", "video"]  # it has no pictures yet


def test_dropping_pictures(store):
    quiz = make_quiz(store)
    quiz.shots = [{"file": f"{n}.jpg"} for n in range(12)]
    drop_pictures(quiz, ["3.jpg", "4.jpg"])
    assert len(quiz.shots) == 10
    with pytest.raises(BuildError):
        drop_pictures(quiz, ["5.jpg"])


def test_a_quiz_keeps_its_voice(store, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    quiz = make_quiz(store)
    assert Build(store, quiz).voice.name == "openai"
    quiz.voice = "silent"
    assert Build(store, quiz).voice.name == "silent"


def test_takes_are_reused_until_a_new_one_is_asked_for(store, monkeypatch):
    spoken = []
    monkeypatch.setattr(SilentVoice, "speak", lambda self, line: spoken.append(line) or np.zeros(4410, np.float32))
    quiz = make_quiz(store)
    build = Build(store, quiz, voice="silent")
    build._record(["One", "Two"])
    build._record(["Two", "Three"])
    assert spoken == ["One", "Two", "Three"]
    build._record(["Two"], retake=True)
    assert spoken == ["One", "Two", "Three", "Two"]


def test_from_command_line_to_playable_video(store, monkeypatch, capsys):
    """The whole pipeline, with a host who talks very fast."""
    monkeypatch.setattr(SilentVoice, "words_per_second", 30.0)
    assert main(["--data", str(store.root), "build", "Lisbon", "--demo", "--now"]) == 0
    quiz = store.current()
    assert quiz.destination.name == "Lisbon" and quiz.voice == "silent"
    assert duration_of(quiz.file("quiz.mp4")) == pytest.approx(quiz.duration, abs=0.2)
    assert quiz.has("poster.jpg") and quiz.has("halftone.png")
    assert len(quiz.clues) == 5 and quiz.clues[-1]["end"] < quiz.duration
    assert store.recent_cities() == ["Lisbon"]

    video = cv2.VideoCapture(str(quiz.file("quiz.mp4")))
    assert (video.get(cv2.CAP_PROP_FRAME_WIDTH), video.get(cv2.CAP_PROP_FRAME_HEIGHT)) == (1280, 720)
    assert video.get(cv2.CAP_PROP_FRAME_COUNT) / video.get(cv2.CAP_PROP_FPS) == pytest.approx(quiz.duration, abs=0.2)

    assert main(["--data", str(store.root), "redo", quiz.id, "script"]) == 1
    assert "published" in capsys.readouterr().err


def test_the_picture_never_jumps(tmp_path):
    """Neighbouring frames of a drive look alike, also where one picture takes over from the next."""
    road = DemoRoad()
    shots = road.download(road.scout(DemoRoad.find_route((53.4, -6.3), (53.35, -6.26)), [i * 14.0 for i in range(8)]), tmp_path)
    drive = pipeline.Drive([Shot.from_dict(s.to_dict()) for s in shots], str(tmp_path), 8.0)
    frames = [drive.frame(t, (320, 180)).astype(int) for t in np.arange(0, 8, 0.1)]
    changes = [np.abs(a - b).mean() for a, b in zip(frames, frames[1:])]
    assert max(changes) < 14
    assert min(changes) > 0.01  # and it never freezes
