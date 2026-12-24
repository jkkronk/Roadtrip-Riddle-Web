import json
import multiprocessing

import cv2
import numpy as np
import pytest
import requests
from conftest import make_quiz

from quiz import jobs, pipeline, short
from quiz.__main__ import main, stages_for
from quiz.audio import RATE, duration_of
from quiz.clues import demo_script
from quiz.destinations import find
from quiz.geo import Route
from quiz.imagery import DemoRoad
from quiz.pipeline import Build, BuildError, Busy, build_lock, drop_pictures, edit_short, find_drive, is_busy, without_secrets
from quiz.voice import Line, SilentVoice, Take


class Country(DemoRoad):
    """Roads in all directions, on which a share of the scenes can be filled."""

    def __init__(self, *shares):
        super().__init__()
        self.shares, self.routes = list(shares), []

    def find_route(self, start, end):
        self.routes.append(DemoRoad.find_route(start, end))
        return self.routes[-1]

    def plan(self, route, landmark=None, height=0.0):
        share = self.shares[len(self.routes) - 1]
        return (super().plan(route)[0], share) if share else ([], 0.0)


@pytest.fixture
def hasty(monkeypatch):
    """A host who says every line in a third of a second."""
    def speak(self, line, mood="game"):
        words = line.split()
        return Take(np.zeros(RATE // 3, np.float32), [[w, n / len(words) / 3, (n + 1) / len(words) / 3] for n, w in enumerate(words)])
    monkeypatch.setattr(SilentVoice, "speak", speak)


def test_it_takes_the_first_road_with_all_scenes():
    country = Country(0.67, 1.0, 1.0)
    assert find_drive(find("Dublin"), country)[0] is country.routes[1]


def test_otherwise_the_road_with_the_most_scenes():
    country = Country(0, 0.67, 0.83, 0.67, 0, 0, 0, 0)
    assert find_drive(find("Dublin"), country)[0] is country.routes[2]


def test_a_city_without_pictures_costs_nothing(store, monkeypatch):
    monkeypatch.setattr(pipeline, "choose_provider", lambda name: Country(*[0] * 8))
    monkeypatch.setattr(pipeline.clues, "write_script", lambda *a, **k: pytest.fail("paid for a script"))
    with pytest.raises(BuildError, match="not enough street pictures"):
        Build(store).run("Dublin")
    assert store.all() == []


def test_a_road_that_circles_a_bay_is_skipped():
    class Bay(DemoRoad):
        find_route = staticmethod(lambda start, end: Route([start, (start[0] + 1, start[1]), end]))
    assert find_drive(find("Dublin"), Bay()) is None


def test_the_route_planner_may_fail_now_and_then():
    class Shaky(Country):
        def find_route(self, start, end):
            super().find_route(start, end)
            if len(self.routes) < 3:
                raise requests.ConnectionError("no")
            return self.routes[-1]
    country = Shaky(1.0, 1.0, 1.0)
    assert find_drive(find("Dublin"), country)[0] is country.routes[2]

    class Down(DemoRoad):
        def find_route(self, start, end):
            raise requests.ConnectionError("no")
    with pytest.raises(BuildError, match="route planner did not answer"):
        find_drive(find("Dublin"), Down())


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
    quiz.file("short.mp4").write_bytes(b"stand-in")
    assert stages_for(quiz, "rest") == []
    quiz.file("quiz.mp4").unlink()
    assert stages_for(quiz, "rest") == ["video"]
    quiz.shots = [{"file": ""}]  # chosen, but not downloaded
    assert stages_for(quiz, "rest") == ["pictures", "video"]
    quiz.clues = []
    assert stages_for(quiz, "rest") == ["script", "pictures", "video"]
    assert stages_for(quiz, "short") == ["script", "pictures", "short"]


def test_a_live_quiz_only_gets_what_was_asked_for(store):
    quiz = make_quiz(store, publish=True)
    quiz.shots = [{"file": "1.jpg"}]
    assert stages_for(quiz, "short") == ["short"]
    assert stages_for(quiz, "cut") == ["short", "video"]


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


def test_only_lines_that_changed_are_recorded_again(store, monkeypatch):
    spoken = []

    def speak(self, line, mood="game"):
        spoken.append(line)
        return Take(np.zeros(4410, np.float32), [[line, 0.0, 0.1]])
    monkeypatch.setattr(SilentVoice, "speak", speak)
    build = Build(store, make_quiz(store), voice="silent")
    build._takes([Line("hook", "One"), Line("clue-1", "Two")])
    takes = build._takes([Line("hook", "One"), Line("clue-1", "Three")])
    assert sorted(spoken[:2]) == ["One", "Two"] and spoken[2:] == ["Three"]
    assert takes["clue-1"].words == [["Three", 0.0, 0.1]] and takes["hook"].seconds == pytest.approx(0.1)
    build._takes([Line("hook", "One")], retake=True)
    assert spoken[3:] == ["One"]


def with_short(store, city="Dublin"):
    quiz = make_quiz(store, city)
    quiz.short = demo_script(quiz.destination).short.model_dump()
    return quiz


def test_editing_the_script_by_hand(store):
    quiz = with_short(store)
    assert edit_short(quiz, {"title": "A new title", "hashtags": "#one two, #three"}) is False
    assert quiz.short["title"] == "A new title" and quiz.short["hashtags"] == ["one", "two", "three"]
    assert edit_short(quiz, {"clue-2": "A brewer  signed a very long lease here.", "tag-2": "Long lease"}) is True
    assert store.get(quiz.id).short["clues"][1]["text"] == "A brewer signed a very long lease here."
    with pytest.raises(BuildError, match="gives away the name"):
        edit_short(quiz, {"hook": "Welcome to Dublin, everybody."})
    assert "Welcome" not in quiz.short["hook"]


def test_your_own_voice_for_the_short_only(store, tmp_path, hasty):
    from test_voice import as_wav, beep
    quiz = with_short(store)
    quiz.intro = {"text": "Where are we going?"}
    folder = tmp_path / "mine"
    folder.mkdir()
    build = Build(store, quiz, voice="silent", own_voice=folder)
    with pytest.raises(Exception, match="hook.wav"):
        build.record_voice()
    for line in short.lines(quiz):
        (folder / f"{line.name}.wav").write_bytes(as_wav(beep(0.8)))
    build.record_voice()
    assert quiz.voice == "own" and quiz.duration > 10
    # Making the short again later does not need the recordings any more.
    takes = Build(store, quiz)._takes(short.lines(quiz))
    assert takes["hook"].seconds == pytest.approx(0.8, abs=0.1)


def frames_of(path):
    video = cv2.VideoCapture(str(path))
    return (video.get(cv2.CAP_PROP_FRAME_WIDTH), video.get(cv2.CAP_PROP_FRAME_HEIGHT)), \
        video.get(cv2.CAP_PROP_FRAME_COUNT) / video.get(cv2.CAP_PROP_FPS)


def test_from_command_line_to_playable_videos(store, capsys, hasty, small_world):
    """The whole pipeline."""
    assert main(["--data", str(store.root), "build", "Lisbon", "--demo", "--now"]) == 0
    quiz = store.current()
    assert quiz.destination.name == "Lisbon" and quiz.voice == "silent"
    assert store.recent_cities() == ["Lisbon"]

    for name in ("short.mp4", "short-clean.mp4"):
        size, seconds = frames_of(quiz.file(name))
        assert size == (1080, 1920)
        assert seconds == pytest.approx(quiz.short["seconds"], abs=0.3)
        assert duration_of(quiz.file(name)) == pytest.approx(quiz.short["seconds"], abs=0.2)
    assert quiz.has("cover.jpg")

    size, seconds = frames_of(quiz.file("quiz.mp4"))
    assert size == (1280, 720) and seconds == pytest.approx(quiz.duration, abs=0.2)
    assert quiz.has("poster.jpg") and quiz.has("halftone.png")
    assert len(quiz.clues) == 5 and quiz.clues[-1]["end"] < quiz.duration

    assert main(["--data", str(store.root), "redo", quiz.id, "script"]) == 1
    assert "published" in capsys.readouterr().err
    assert main(["--data", str(store.root), "lines", quiz.id]) == 0
    assert "hook.wav" in capsys.readouterr().out


def test_just_a_short(store, monkeypatch, hasty, small_world):
    monkeypatch.setattr(short, "render", lambda drive, quiz, *a, **k: quiz.file("short.mp4").write_bytes(b"stand-in"))
    monkeypatch.setattr(pipeline, "render_drive", lambda *a, **k: pytest.fail("made the drive for the site"))
    assert main(["--data", str(store.root), "build", "--demo", "--only", "short"]) == 0
    quiz, = store.drafts()
    assert quiz.destination.name in pipeline.clues.examples()
    assert quiz.has("short.mp4") and not quiz.ready


def test_the_facts_and_the_doubts_are_kept(store, monkeypatch):
    quiz = make_quiz(store)
    script = demo_script(quiz.destination)
    monkeypatch.setattr(pipeline.facts, "look_up", lambda city: None)
    monkeypatch.setattr(pipeline.clues, "write_script", lambda city, facts: (script, ["The hook: no proof"]))
    Build(store, quiz).script()
    saved = json.loads(quiz.file("quiz.json").read_text())["short"]
    assert "Wikipedia could not be reached" in saved["doubts"][0] and saved["doubts"][1] == "The hook: no proof"
