import cv2
import numpy as np
import pytest
from conftest import make_quiz

from quiz import short
from quiz.clues import demo_script
from quiz.render import Sticker
from quiz.short import SEGMENTS, Captions, Edit, Timeline, lines, pick_scenes, post_text
from quiz.voice import MOODS, SilentVoice, record


class StillDrive:
    """A grey road that does not move."""
    scenes = [None]

    def frame(self, now, size):
        return np.full((size[1], size[0], 3), 110, np.uint8)

    def scene_at(self, now):
        return None


@pytest.fixture
def quiz(store):
    quiz = make_quiz(store, "Lisbon")
    quiz.short = demo_script(quiz.destination).short.model_dump()
    return quiz


@pytest.fixture
def takes(quiz):
    script = lines(quiz)
    return {line.name: take for line, take in zip(script, record(SilentVoice(), script))}


def test_the_host_never_says_the_city_before_the_answer(quiz):
    script = lines(quiz)
    names = [line.name for line in script]
    assert names == ["hook", "rules", "clue-1", "clue-2", "clue-3", "answer", "payoff", "question"]
    before = " ".join(line.text for line in script[:names.index("answer")])
    assert "Lisbon" not in before and "Lisbon" in script[names.index("answer")].text
    assert all(line.mood in MOODS for line in script)
    assert script == lines(quiz)  # the same quiz always gets the same words


def test_the_cuts_are_on_the_beat_and_nobody_talks_over_anybody(takes):
    plan = Timeline.plan(takes)
    assert list(plan.cuts) == list(SEGMENTS)
    assert all((cut / 0.5).is_integer() for cut in [*plan.cuts.values(), plan.seconds])
    ends = 0.0
    for name, take in takes.items():
        assert plan.starts[name] >= ends
        ends = plan.starts[name] + take.seconds
    assert ends <= plan.seconds < 35
    assert plan.starts["hook"] < 0.1
    assert plan.reveal - plan.counts[0] == 3


@pytest.mark.parametrize("count", range(1, 8))
def test_any_number_of_scenes_fills_the_whole_video(takes, count):
    plan = Timeline.plan(takes)
    times = plan.scenes(count)
    assert len(times) == count
    assert times[0][0] == 0 and times[-1][1] == plan.seconds
    assert all(a[1] == b[0] and a[0] < a[1] for a, b in zip(times, times[1:]))
    if count > 1:
        assert times[-1][0] == plan.reveal  # the answer always gets a view of its own


def test_the_last_scenes_are_used():
    class Shot:
        def __init__(self, scene):
            self.scene = scene
    shots, count = pick_scenes([Shot(n // 2) for n in range(18)])
    assert count == 7 and shots[0].scene == 2 and shots[-1].scene == 8


def words(text, pace=0.3):
    return [(word, n * pace, (n + 1) * pace) for n, word in enumerate(text.split())]


def test_captions_follow_the_host():
    captions = Captions(words("In 1755, it lost most of its buildings to an earthquake."), breaks=[2.3])
    shown = [(start, until, len(cards)) for start, until, cards in captions.cards]
    assert [n for _, _, n in shown] == [2, 3, 3, 3]  # In 1755 / it lost most / of its buildings / to an earthquake
    assert all(a[1] <= b[0] + 1e-9 for a, b in zip(shown, shown[1:]))
    assert all(until <= 2.3 for start, until, _ in shown if start < 2.3)
    picture = np.zeros((1920, 1080, 3), np.uint8)
    captions.put_on(picture, 0.4)
    rows, columns = np.nonzero(picture.any(axis=2))
    assert rows.min() > 1000 and rows.max() < 1500 and columns.max() < 960


def test_names_stay_together():
    groups = Captions._groups(words("A red bridge that belongs in San Francisco. Next."))
    assert [" ".join(word for word, _, _ in group) for group in groups] == \
        ["A red bridge", "that belongs", "in San Francisco.", "Next."]


def test_everything_important_stays_clear_of_the_buttons(quiz, takes):
    """The apps cover the top and the bottom, and on the lower half also the right side."""
    plan = Timeline.plan(takes)
    edit = Edit(StillDrive(), quiz, takes, plan)
    edit.confetti.pieces = []
    for now in (0.0, 1.0, *(cut + 1.2 for cut in plan.cuts.values()), plan.seconds - 0.4):
        changed = (np.abs(edit.frame(now).astype(int) - 110) > 12).any(axis=2)
        assert changed[230:1510].any()
        assert not changed[:170].any() and not changed[1510:].any()
        assert not changed[1000:, 960:].any()


def test_the_hook_can_be_read_in_the_very_first_frame(quiz, takes):
    edit = Edit(StillDrive(), quiz, takes, Timeline.plan(takes))
    first, later = edit.frame(0.0), edit.frame(0.8)
    assert np.array_equal(first, later)
    yellow = (np.abs(first.astype(int) - (0, 205, 255)) < 12).all(axis=2)
    assert yellow[252:700].mean() > 0.35


def test_the_answer_only_shows_at_the_reveal(quiz, takes):
    plan = Timeline.plan(takes)
    edit = Edit(StillDrive(), quiz, takes, plan)
    shown = []
    edit.town = type("Spy", (), {"put_on": lambda self, frame, **more: shown.append(True)})()
    edit.frame(plan.reveal - 1 / 30)
    assert not shown
    edit.frame(plan.reveal + 0.1)
    assert shown


def test_the_town_sign_makes_room_for_the_view(quiz, takes):
    plan = Timeline.plan(takes)
    edit = Edit(StillDrive(), quiz, takes, plan)
    edit.confetti.pieces = []

    def yellow(now):
        return (np.abs(edit.frame(now)[252:700].astype(int) - (0, 205, 255)) < 12).all(axis=2).mean()
    assert yellow(plan.reveal + 1) > 0.5
    assert 0.05 < yellow(plan.reveal + short.TOWN_SIGN + 0.5) < 0.25


def test_long_names_and_texts_fit_on_their_signs(store):
    quiz = make_quiz(store, "Rio de Janeiro")
    for text in ("Rio de Janeiro", "Santiago de Compostela", "Llanfairpwllgwyngyll", quiz.destination.name * 3):
        sticker = short.text_sign(text, (255, 205, 0), (20, 20, 20), "Brazil", largest=230)
        ink = sticker.alpha[..., 0] * (sticker.colour.sum(axis=2) < 90)
        columns = np.nonzero(ink[30:-30].any(axis=0))[0]
        assert columns.min() >= 11 and columns.max() <= short.SIGN[2] - 11
        assert short.small_sign(f"{text}, Brazil", (255, 205, 0), (20, 20, 20)).alpha.shape[1] <= short.SIGN[2]


def test_the_post_credits_everybody(quiz):
    quiz.shots = [{"source": "mapillary/1", "author": "anna", "licence": "CC BY-SA 4.0"},
                  {"source": "mapillary/2", "author": "anna", "licence": "CC BY-SA 4.0"},
                  {"source": "panoramax/3", "author": "IGN", "licence": "Etalab 2.0"}]
    text = post_text(quiz)
    assert "Lisbon" not in text and "#geography" in text
    assert "Photos: anna (Mapillary, CC BY-SA 4.0); IGN (Panoramax, Etalab 2.0)." in text
    assert "This video may be shared under CC BY-SA 4.0." in text
    quiz.shots = quiz.shots[2:]
    assert "This video" not in post_text(quiz)


def test_stickers_may_hang_over_the_edge():
    from PIL import Image
    frame = np.zeros((40, 40, 3), np.uint8)
    sticker = Sticker(Image.new("RGBA", (20, 20), (255, 0, 0, 255)), (30, -10))
    sticker.put_on(frame)
    assert (frame[:10, 30:] == (0, 0, 255)).all() and frame[10:].max() == 0
    sticker.put_on(frame, dx=-15, dy=30, scale=(0.5, 0.5))
    assert cv2.countNonZero(frame[20:, :, 2]) == 100
    sticker.put_on(frame, dx=500)
