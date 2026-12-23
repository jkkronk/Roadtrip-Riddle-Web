import os
import sqlite3
import subprocess
import sys
from datetime import timedelta

import pytest
from conftest import ROOT, make_quiz

from models import GameScore, User, db
from quiz.store import exclusive, utcnow


@pytest.fixture
def today(shelf):
    return make_quiz(shelf, "Dublin", publish=True)


def sign_in(client, google_id="google-1", quiz=None, score=None):
    """A browser that is signed in, and has optionally finished a round."""
    with client.session_transaction() as session:
        session["google_id"] = google_id
        if quiz:
            session["rounds"] = {quiz.id: [1.0, 0, score, 1]}


@pytest.mark.parametrize("url", ["/", "/play", "/high_scores", "/archive", "/info", "/already_submitted"])
def test_pages(client, today, url):
    response = client.get(url)
    assert response.status_code == 200
    policy = response.headers["Content-Security-Policy"]
    assert "default-src 'self'" in policy and "script-src" not in policy
    assert "<script>" not in response.get_data(as_text=True)


def test_before_the_first_quiz(client):
    assert client.get("/").status_code == 200
    assert client.get("/high_scores").status_code == 200
    assert client.get("/archive").status_code == 200
    assert client.get("/play").status_code == 503
    assert client.get("/score").status_code == 302
    assert client.get("/get_video").status_code == 404
    assert client.get("/healthz").get_json() == {"ok": False, "quiz": None}


def test_old_addresses_still_lead_somewhere(client, today):
    assert client.get("/video").headers["Location"] == "/play"
    assert client.get("/explanations").headers["Location"] == "/score#clues"
    assert client.get("/get_video", follow_redirects=True).data == b"stand-in quiz.mp4"


def test_media(client, today):
    today.file("web.wav").write_bytes(b"not for players")
    page = client.get("/play").get_data(as_text=True)
    assert f"/media/{today.id}/quiz.mp4?v=" in page
    part = client.get(f"/media/{today.id}/quiz.mp4", headers={"Range": "bytes=0-7"})
    assert (part.status_code, part.data) == (206, b"stand-in")  # Safari only plays videos it can seek in
    for name in ("quiz.json", "web.wav", "..%2fquiz.json"):
        assert client.get(f"/media/{today.id}/{name}").status_code == 404


def test_only_fingerprinted_files_are_cached_for_long(client, today):
    def cached(url):
        return "immutable" in client.get(url).headers.get("Cache-Control", "")
    assert cached("/static/app.css?v=1")
    assert not cached("/static/app.css")
    assert not cached("/?v=1")
    assert not cached("/static/missing.css?v=1")


# The leaderboard


def test_getting_on_the_board(client, today):
    sign_in(client, quiz=today, score=77)
    assert "username" in client.get("/submit_score").get_data(as_text=True)
    page = client.post("/submit_username", data={"username": "Road_Runner"}, follow_redirects=True).get_data(as_text=True)
    assert "77 points are on the board, Road_Runner" in page
    board = client.get("/high_scores").get_data(as_text=True)
    assert board.count("Road_Runner") == 2  # today and this month
    assert client.get("/submit_score").headers["Location"].endswith("/already_submitted")
    assert GameScore.query.count() == 1


def test_a_name_cannot_be_taken_twice(client, app, today):
    db.session.add(User(google_user_id="google-2", user_name="Road_Runner"))
    db.session.commit()
    sign_in(client, quiz=today, score=50)
    response = client.post("/submit_username", data={"username": "road_runner"})
    assert response.status_code == 400 and "already drives under that name" in response.get_data(as_text=True)
    response = client.post("/submit_username", data={"username": "<script>alert(1)</script>"})
    assert response.status_code == 400 and "<script>alert" not in response.get_data(as_text=True)
    assert User.query.count() == 1


def test_nobody_can_pose_as_another_google_account(client, app, today):
    """The first version believed the account id in the form."""
    db.session.add(User(google_user_id="victim", user_name="Victim"))
    db.session.commit()
    assert client.post("/submit_username", data={"username": "Mallory", "google_user_id": "victim"}).status_code == 302
    assert User.query.count() == 1
    sign_in(client, "mallory", today, 10)
    client.post("/submit_username", data={"username": "Mallory", "google_user_id": "victim"})
    assert {(u.google_user_id, u.user_name) for u in User.query} == {("victim", "Victim"), ("mallory", "Mallory")}


def test_no_score_without_a_finished_ranked_round(client, app, shelf, today):
    db.session.add(User(google_user_id="google-1", user_name="Eager"))
    db.session.commit()
    sign_in(client)
    assert "Finish today" in client.get("/submit_score", follow_redirects=True).get_data(as_text=True)
    old = make_quiz(shelf, "Oslo", publish=utcnow() - timedelta(days=1))
    with client.session_transaction() as session:
        session["rounds"] = {old.id: [1.0, 0, 99, 0]}
        session["submit_quiz"] = old.id
    assert "for fun" in client.get("/submit_score", follow_redirects=True).get_data(as_text=True)
    assert GameScore.query.count() == 0


def test_deleting_an_account_has_to_be_confirmed(client, app, today):
    user = User(google_user_id="google-1", user_name="Leaving")
    user.scores.append(GameScore(score=5, quiz_id=today.id))
    db.session.add(user)
    db.session.commit()
    assert "to=delete" in client.get("/delete_score").headers["Location"]
    sign_in(client)
    assert "Leaving" in client.get("/delete_score").get_data(as_text=True)
    assert User.query.count() == 1
    client.post("/delete_score")
    assert User.query.count() == GameScore.query.count() == 0


def test_signing_in(client, monkeypatch, today):
    import server
    from authlib.integrations.base_client import OAuthError
    monkeypatch.setattr(server.google, "authorize_redirect", lambda url: server.redirect(f"https://google.example/?back={url}"))
    assert "back=http://localhost/login/authorized" in client.get("/login?to=delete").headers["Location"]
    monkeypatch.setattr(server.google, "authorize_access_token", lambda: {"userinfo": {"sub": "google-9"}})
    assert client.get("/login/authorized").headers["Location"].endswith("/delete_score")
    assert client.get("/login/authorized").headers["Location"].endswith("/submit_score")

    def refused():
        raise OAuthError("access_denied")
    monkeypatch.setattr(server.google, "authorize_access_token", refused)
    assert "did not go through" in client.get("/login/authorized", follow_redirects=True).get_data(as_text=True)


# Installing over an older version, and starting up

OLD_SCHEMA = """
CREATE TABLE user (id INTEGER NOT NULL PRIMARY KEY, google_user_id VARCHAR(100), user_name VARCHAR(50), daily_score INTEGER);
CREATE TABLE game_score (id INTEGER NOT NULL PRIMARY KEY, score INTEGER NOT NULL, played_at DATETIME NOT NULL,
                         user_id INTEGER NOT NULL, FOREIGN KEY(user_id) REFERENCES user (id));
INSERT INTO user VALUES (1, 'g1', 'Old_Timer', 40), (2, 'g2', 'Regular', NULL);
INSERT INTO game_score VALUES (1, 40, datetime('now'), 1), (2, 30, datetime('now'), 1), (3, 90, '2024-01-01 10:00:00', 2);
"""


def run_app(folder, code="import server"):
    env = {**os.environ, "RR_DATA_PATH": str(folder), "DATABASE_URL": f"sqlite:///{folder}/app.db"}
    return subprocess.Popen([sys.executable, "-c", code], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def test_scores_survive_the_upgrade(tmp_path):
    with sqlite3.connect(tmp_path / "app.db") as old:
        old.executescript(OLD_SCHEMA)
    code = """if True:
        import server
        from models import *
        with server.app.app_context():
            print(monthly_board())
            db.session.add(User(google_user_id='g3', user_name='New')); db.session.commit()
            db.session.add(GameScore(score=9, user_id=3, quiz_id='20260101-aaaaaa')); db.session.commit()
            prepare_database()
            print(daily_board('20260101-aaaaaa'), User.query.count())"""
    out, errors = run_app(tmp_path, code).communicate(timeout=60)
    assert out.splitlines() == ["[('Old_Timer', 70)]", "[('New', 9)] 3"], errors


def test_workers_start_one_after_another(tmp_path):
    """Otherwise two of them create the same table, and one does not come up."""
    with exclusive(tmp_path / "startup.lock"):
        workers = [run_app(tmp_path, "import server; print(server.app.secret_key)") for _ in range(3)]
        with pytest.raises(subprocess.TimeoutExpired):
            workers[0].wait(timeout=4)
        assert not (tmp_path / "app.db").exists()
    results = [worker.communicate(timeout=60) for worker in workers]
    assert all(worker.returncode == 0 for worker in workers), results
    keys = {out.strip() for out, _ in results}
    assert len(keys) == 1 and len(keys.pop()) == 64
