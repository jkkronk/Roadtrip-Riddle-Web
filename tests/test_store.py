import json
from datetime import datetime, timedelta, timezone

import pytest
from conftest import make_quiz

from quiz.audio import run_ffmpeg
from quiz.store import Store, next_rollover, utcnow


def utc(*parts):
    return datetime(*parts, tzinfo=timezone.utc)


@pytest.mark.parametrize("now,expected", [
    (utc(2026, 1, 10, 3, 59), utc(2026, 1, 10, 4)),  # winter, one hour ahead of UTC
    (utc(2026, 1, 10, 4, 0), utc(2026, 1, 11, 4)),
    (utc(2026, 7, 10, 2, 59), utc(2026, 7, 10, 3)),  # summer, two hours ahead
    (utc(2026, 3, 28, 12), utc(2026, 3, 29, 3)),  # the night the clocks change
    (utc(2026, 10, 24, 12), utc(2026, 10, 25, 4)),
])
def test_rollover_is_at_five_in_brussels_all_year(now, expected):
    assert next_rollover(now) == expected


def test_a_draft_is_not_live(store):
    make_quiz(store)
    assert store.current() is None and len(store.drafts()) == 1


def test_a_planned_quiz_takes_over_by_itself(store):
    today = make_quiz(store, "Dublin", publish=utcnow() - timedelta(hours=2))
    tomorrow = make_quiz(store, "Lisbon", publish=utcnow() + timedelta(hours=5))
    assert store.current().id == today.id
    assert [q.id for q in store.scheduled()] == [tomorrow.id]
    assert store.current(utcnow() + timedelta(hours=6)).id == tomorrow.id


def test_planning_fills_the_days_in_order(store):
    slots = []
    for city in ("Dublin", "Lisbon", "Oslo"):
        slots.append(store.next_free_slot())
        make_quiz(store, city, publish=slots[-1])
    assert slots == sorted(set(slots))
    assert slots[1] - slots[0] < timedelta(hours=26)


def test_only_finished_quizzes_can_be_published(store):
    quiz = make_quiz(store)
    quiz.file("quiz.mp4").unlink()
    with pytest.raises(ValueError):
        store.publish(quiz)


@pytest.mark.parametrize("quiz_id", ["", "..", "../../etc", "20260101-abcde/", "20260101-ABCDEF", None])
def test_ids_are_checked_before_touching_the_disk(store, quiz_id):
    assert store.get(quiz_id) is None


def test_changes_by_another_process_are_seen(store):
    quiz = make_quiz(store)
    other = Store(store.root)
    changed = other.get(quiz.id)
    changed.credit = "Somebody else"
    changed.save()
    assert store.get(quiz.id).credit == "Somebody else"


def test_pruning_keeps_recent_quizzes(store):
    quizzes = [make_quiz(store, publish=utcnow() - timedelta(days=n)) for n in range(6)]
    for quiz in quizzes:
        quiz.file("frames").mkdir()
    store.prune(keep=4, keep_frames=2)
    assert [q.id for q in store.live()] == [q.id for q in quizzes[:4]]
    assert [q.file("frames").exists() for q in quizzes[:4]] == [True, True, False, False]


def test_a_quiz_from_the_first_version_keeps_playing(tmp_path):
    run_ffmpeg("-f", "lavfi", "-i", "color=yellow:s=64x36:r=5:d=12", "-f", "lavfi", "-i", "sine=d=12", tmp_path / "quiz.mp4")
    (tmp_path / "quiz.json").write_text(json.dumps({
        "city": "Dublin", "clues": ["A short one", "A clue that is rather longer"], "explanations": ["Because", "Why not"]}))
    store = Store(tmp_path)
    store.import_legacy()
    quiz = store.current()
    assert quiz.destination.country == "Ireland"
    assert quiz.duration > 10
    assert 0 < quiz.clues[0]["start"] < quiz.clues[1]["start"] < quiz.duration
    store.import_legacy()
    assert len(store.all()) == 1
