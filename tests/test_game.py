import re
from datetime import timedelta
from html import unescape

import pytest
from conftest import make_quiz

from game import LAST_CHANCE, REMEMBERED_ROUNDS, WRONG_TURN, calculate_score, is_valid_username
from quiz.store import utcnow


@pytest.mark.parametrize("elapsed,wrong,score", [
    (0, 0, 100), (-3, 0, 100), (25, 0, 50), (25, 3, 50 - 3 * WRONG_TURN), (49.9, 0, 1), (49, 40, 1), (50, 0, 0), (500, 0, 0)])
def test_score(elapsed, wrong, score):
    assert calculate_score(elapsed, 50, wrong) == score


@pytest.mark.parametrize("name,valid", [
    ("abc_123", True), ("Aa", True), ("a" * 20, True), ("a" * 21, False), ("", False), (None, False), ("abc!", False),
    ("a b", False), ("abc\n", False), ("<b>", False), ("é", False)])
def test_usernames(name, valid):
    assert is_valid_username(name) is valid


@pytest.fixture
def today(shelf):
    return make_quiz(shelf, "Dublin", publish=True)


def start(client, quiz):
    return client.post(f"/api/rounds/{quiz.id}/start")


def guess(client, quiz, text):
    return client.post(f"/api/rounds/{quiz.id}/guess", json={"guess": text}).get_json()


def test_a_round_from_start_to_score(client, today, clock):
    assert start(client, today).get_json()["elapsed"] == 0
    clock(10)
    answer = guess(client, today, "Berlin")
    assert (answer["result"], answer["wrong"], answer["warmth"]) == ("wrong", 1, "warm")
    clock(5)
    answer = guess(client, today, "dublín")
    assert answer["result"] == "correct" and answer["score"] == 70 - WRONG_TURN
    page = client.get(answer["next"]).get_data(as_text=True)
    assert "Dublin" in page and f"<strong>{70 - WRONG_TURN}</strong>" in page
    assert client.get("/play").status_code == 302  # no second try


def test_the_answer_is_not_in_the_page(client, today, clock):
    """Issue 17: it used to be in the source, for everybody who knew where to look."""
    seen = [client.get(url).get_data(as_text=True) for url in ("/", "/play", f"/play/{today.id}", "/archive", "/high_scores")]
    seen.append(start(client, today).get_data(as_text=True))
    clock(6)
    seen.append(str(guess(client, today, "Oslo")))
    seen.append(client.get(f"/api/rounds/{today.id}/clues").get_data(as_text=True))
    seen.append(client.get("/static/cities.txt").get_data(as_text=True))
    text = unescape(" ".join(seen))
    assert not re.search(r"dublin|ireland|53\.3|O'Connell", text, re.I)
    assert "Explanation" not in text


def test_clues_come_when_the_host_reads_them(client, today, clock):
    clues = f"/api/rounds/{today.id}/clues"
    assert client.get(clues).status_code == 409  # not before the clock runs
    start(client, today)
    assert client.get(clues).get_json()["clues"] == []
    clock(3)
    assert [c["number"] for c in client.get(clues).get_json()["clues"]] == [1]
    clock(10)
    assert [c["number"] for c in client.get(clues).get_json()["clues"]] == [1, 2]


def test_reloading_does_not_reset_the_clock(client, today, clock):
    start(client, today)
    clock(20)
    assert "still running" in client.get("/play").get_data(as_text=True)
    assert start(client, today).get_json()["elapsed"] == 20


def test_too_late(client, today, clock):
    start(client, today)
    clock(50 + LAST_CHANCE - 1)
    assert guess(client, today, "Berlin")["result"] == "wrong"
    clock(2)
    answer = guess(client, today, "Dublin")
    assert (answer["result"], answer["score"]) == ("over", 0)


def test_leaving_the_tab_open_ends_the_round(client, today, clock):
    start(client, today)
    clock(3600)
    assert client.get("/play").status_code == 302
    assert "The car got there first" in client.get("/score").get_data(as_text=True)


def test_giving_up(client, today, clock):
    start(client, today)
    answer = client.post(f"/api/rounds/{today.id}/give-up").get_json()
    assert (answer["result"], answer["score"]) == ("over", 0)
    assert guess(client, today, "Dublin")["score"] == 0


def test_nonsense_costs_nothing(client, today, clock):
    start(client, today)
    for nothing in ("", "   ", "?!", None):
        assert guess(client, today, nothing or "")["result"] == "empty"
    assert client.post(f"/api/rounds/{today.id}/guess", data="not json").get_json()["result"] == "empty"


def test_the_score_page_needs_a_finished_round(client, today, clock):
    assert client.get("/score").headers["Location"].endswith("/play")
    start(client, today)
    assert client.get("/score").status_code == 302


def test_what_the_player_sends_cannot_set_the_score(client, today, clock):
    start(client, today)
    clock(25)
    client.set_cookie("score", "100")
    client.set_cookie("start_time", "9999999999")
    answer = client.post(f"/api/rounds/{today.id}/guess?score=100", json={"guess": "Dublin", "score": 100, "elapsed": 0})
    assert answer.get_json()["score"] == 50


def test_drafts_and_planned_drives_are_secret(client, shelf, today):
    draft = make_quiz(shelf, "Oslo")
    planned = make_quiz(shelf, "Lisbon", publish=utcnow() + timedelta(hours=3))
    for quiz in (draft, planned):
        for url in (f"/play/{quiz.id}", f"/score/{quiz.id}", f"/media/{quiz.id}/quiz.mp4"):
            assert client.get(url).status_code == 404
        assert start(client, quiz).status_code == 404


def test_old_drives_can_be_played_for_fun(client, shelf, clock):
    old = make_quiz(shelf, "Oslo", publish=utcnow() - timedelta(days=1))
    make_quiz(shelf, "Dublin", publish=True)
    assert f"/play/{old.id}" in client.get("/archive").get_data(as_text=True)
    start(client, old)
    guess(client, old, "Oslo")
    page = client.get(f"/score/{old.id}").get_data(as_text=True)
    assert "Oslo" in page and "Put it on the board" not in page
    assert client.get("/play").status_code == 200  # today's is still to be played


def test_streaks(client, shelf, clock):
    days = [make_quiz(shelf, city, publish=utcnow() - timedelta(days=n))
            for n, city in enumerate(("Dublin", "Oslo", "Lisbon", "Rome"))]
    with client.session_transaction() as session:
        session["rounds"] = {days[1].id: [1, 0, 40, 1], days[2].id: [1, 0, 60, 1], days[3].id: [1, 0, 0, 1]}
    start(client, days[0])
    guess(client, days[0], "Dublin")
    page = client.get("/score").get_data(as_text=True)
    assert re.findall(r"<dt>([^<]+)</dt><dd>(\d+)</dd>", page) == [
        ("drives", "4"), ("solved", "3"), ("in a row", "3"), ("best score", "100")]


def test_the_cookie_stays_small_enough(client, shelf, today, clock):
    with client.session_transaction() as session:
        session["rounds"] = {f"20260101-{n:06x}": [1_700_000_000.12 + n, 12, 88, 1] for n in range(200)}
    response = start(client, today)
    assert len(response.headers["Set-Cookie"]) < 4000
    with client.session_transaction() as session:
        assert len(session["rounds"]) == REMEMBERED_ROUNDS and today.id in session["rounds"]
