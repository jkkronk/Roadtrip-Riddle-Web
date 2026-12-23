from datetime import timedelta

import numpy as np
import pytest
from conftest import make_quiz

import admin
from models import GameScore, User, daily_board, db, monthly_board
from quiz import jobs, pipeline
from quiz.clues import demo_script
from quiz.imagery import DemoRoad
from quiz.store import utcnow
from quiz.voice import SilentVoice, Take

BOSS = ("boss", "open sesame")
LEGACY = ["/clear_daily_highscore", "/clear_quiz", "/new_quiz_random", "/new_quiz/Dublin", "/new_frames", "/new_video"]


@pytest.fixture
def started(monkeypatch):
    """The command lines of builds that would have been started."""
    commands = []
    monkeypatch.setattr(jobs.subprocess, "Popen", lambda command, **options: commands.append(command))
    return commands


@pytest.mark.parametrize("url", ["/admin", "/admin/job", "/admin/quiz/20260101-aaaaaa", "/admin/media/20260101-aaaaaa/quiz.mp4", *LEGACY])
def test_everything_needs_the_password(client, url):
    assert client.get(url).status_code == 401
    assert client.get(url, auth=("boss", "wrong")).status_code == 401


def test_without_a_password_set_nobody_gets_in(client, monkeypatch):
    monkeypatch.delenv("FLASK_PASSWORD")
    assert client.get("/admin", auth=("boss", "")).status_code == 401
    monkeypatch.setenv("FLASK_PASSWORD", "")
    assert client.get("/admin", auth=("boss", "")).status_code == 401


def test_other_websites_cannot_use_the_admins_browser(client, started):
    for site, status in (("cross-site", 403), ("same-site", 403), ("same-origin", 302), (None, 302)):
        headers = {"Sec-Fetch-Site": site} if site else {}
        assert client.post("/admin/build", auth=BOSS, headers=headers).status_code == status
    assert client.get("/new_quiz_random", auth=BOSS, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403


def test_the_overview(client, shelf):
    make_quiz(shelf, "Dublin", publish=True)
    make_quiz(shelf, "Lisbon", publish=utcnow() + timedelta(hours=9))
    make_quiz(shelf, "Oslo")
    page = client.get("/admin", auth=BOSS).get_data(as_text=True)
    assert all(city in page for city in ("Dublin, Ireland", "Lisbon, Portugal", "Oslo, Norway"))


def test_starting_a_build(client, started):
    client.post("/admin/build", auth=BOSS, data={"city": "--now", "source": "demo", "publish": "draft", "only": "short"})
    command = started[0]
    assert command[command.index("build"):] == ["build", "--source", "demo", "--draft", "--only", "short", "--", "--now"]
    assert client.get("/admin/job", auth=BOSS).get_json()["title"] == "New quiz: --now"
    assert client.post("/admin/build", auth=BOSS, data={"source": "somewhere"}).status_code == 400
    assert client.post("/admin/build", auth=BOSS, data={"only": "--help"}).status_code == 400


def test_publishing_and_taking_down(client, shelf):
    quiz = make_quiz(shelf)
    act = f"/admin/quiz/{quiz.id}"
    assert client.get(act, auth=BOSS).status_code == 200
    client.post(f"{act}/schedule", auth=BOSS)
    assert [q.id for q in shelf.scheduled()] == [quiz.id]
    client.post(f"{act}/unpublish", auth=BOSS)
    client.post(f"{act}/publish", auth=BOSS)
    assert shelf.current().id == quiz.id
    client.post(f"{act}/delete", auth=BOSS)
    assert shelf.all() == [] and not quiz.folder.exists()
    assert client.post(f"{act}/explode", auth=BOSS).status_code == 404


def test_removing_pictures(client, shelf, started):
    quiz = make_quiz(shelf)
    quiz.shots = [{"file": f"{n}.jpg", "captured": ""} for n in range(12)]
    quiz.save()
    client.post(f"/admin/quiz/{quiz.id}/drop", auth=BOSS, data={"file": ["1.jpg", "2.jpg"]})
    assert len(shelf.get(quiz.id).shots) == 10
    assert started[0][-3:] == ["redo", quiz.id, "cut"]
    page = client.post(f"/admin/quiz/{quiz.id}/drop", auth=BOSS, follow_redirects=True).get_data(as_text=True)
    assert "No pictures selected" in page


def test_the_page_of_a_short(client, shelf, started):
    quiz = make_quiz(shelf, "Lisbon")
    quiz.short = {**demo_script(quiz.destination).short.model_dump(), "doubts": ["The hook: <no proof>"], "article": ""}
    quiz.shots = [{"file": f"{n}.jpg", "scene": n // 6, "author": "anna", "licence": "CC BY-SA 4.0", "source": f"mapillary/{n}"}
                  for n in range(12)]
    quiz.file("frames").mkdir()
    quiz.file("short.mp4").write_bytes(b"stand-in")
    quiz.save()
    page = client.get(f"/admin/quiz/{quiz.id}", auth=BOSS).get_data(as_text=True)
    assert "&lt;no proof&gt;" in page and "Scene 2" in page and "Photos: anna (Mapillary" in page
    assert "short-clean.mp4" in page and quiz.short["hook"] in page
    edit = f"/admin/quiz/{quiz.id}/edit"
    client.post(edit, auth=BOSS, data={"title": "Another title"})
    assert shelf.get(quiz.id).short["title"] == "Another title" and started == []
    client.post(edit, auth=BOSS, data={"hook": "Another hook that is good."})
    assert started[0][-3:] == ["redo", quiz.id, "short"]
    answer = client.post(edit, auth=BOSS, data={"hook": "Lisbon is old."}, follow_redirects=True).get_data(as_text=True)
    assert "gives away the name" in answer


def test_admin_media_stays_in_its_folder(client, shelf):
    quiz = make_quiz(shelf)
    assert client.get(f"/admin/media/{quiz.id}/quiz.json", auth=BOSS).status_code == 200
    assert client.get(f"/admin/media/{quiz.id}/../../.secret_key", auth=BOSS).status_code == 404
    assert client.get(f"/admin/media/{quiz.id}/%2e%2e/%2e%2e/.secret_key", auth=BOSS).status_code == 404


def test_clearing_the_board_keeps_the_month(client, shelf):
    quiz = make_quiz(shelf, publish=True)
    user = User(google_user_id="g", user_name="Racer")
    user.scores.append(GameScore(score=60, quiz_id=quiz.id))
    db.session.add(user)
    db.session.commit()
    assert daily_board(quiz.id) == [("Racer", 60)]
    assert client.get("/clear_daily_highscore", auth=BOSS).data == b"Daily highscores cleared!"
    assert daily_board(quiz.id) == []
    assert monthly_board() == [("Racer", 60)]


def test_the_old_scheduled_job_still_makes_a_quiz(client, shelf, monkeypatch, small_world):
    """The first version was driven by calling these addresses in this order."""
    monkeypatch.setattr(pipeline, "choose_provider", lambda name: DemoRoad())
    monkeypatch.setattr(pipeline.facts, "look_up", lambda city: None)
    monkeypatch.setattr(pipeline.clues, "write_script", lambda city, facts: (demo_script(city), []))
    monkeypatch.setattr(pipeline, "choose_voice", lambda name: SilentVoice())
    monkeypatch.setattr(SilentVoice, "speak", lambda self, line, mood="game": Take(np.zeros(4410, np.float32), [[line, 0, 0.1]]))
    old = make_quiz(shelf, "Oslo", publish=utcnow() - timedelta(days=1))
    for url, text in (("/clear_daily_highscore", b"cleared"), ("/clear_quiz", b"cleared"), ("/new_quiz/Dublin", b"Dublin"),
                      ("/new_frames", b"Frames created!")):
        response = client.get(url, auth=BOSS)
        assert response.status_code == 200 and text in response.data
        assert shelf.current().id == old.id  # players keep yesterday's until the new one is complete
    assert client.get("/new_video", auth=BOSS).data == b"Video created!"
    assert shelf.current().destination.name == "Dublin"
    assert client.get("/new_video", auth=BOSS).status_code == 409


def test_a_failing_scheduled_job_says_why_without_the_key(client, monkeypatch):
    def fail(name):
        raise ValueError("GET https://maps.example/?key=SECRET was refused")
    monkeypatch.setattr(pipeline, "choose_provider", fail)
    response = client.get("/new_quiz/Dublin", auth=BOSS)
    assert response.status_code == 500 and b"was refused" in response.data and b"SECRET" not in response.data


def test_services_show_no_keys(app, monkeypatch):
    monkeypatch.setenv("MAPILLARY_API_TOKEN", "very-secret")
    assert ("Mapillary", True) in admin.services()
