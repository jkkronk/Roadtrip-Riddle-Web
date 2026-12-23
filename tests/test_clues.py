from types import SimpleNamespace

import pytest

from quiz.clues import Clue, Script, demo_script, find_problems, spoils_answer, write_script
from quiz.destinations import all_destinations, find

DUBLIN = find("Dublin")


def script(*texts):
    return Script(clues=[Clue(text=text, explanation="Because.") for text in texts])


GOOD = script(*(f"This is a fine clue about something, number {n}..." for n in range(5)))
SPOILED = script(*(f"This is a fine clue about something, number {n}..." for n in range(4)), "We are off to Dublin's fair city...")


class Writer:
    """Stands in for the OpenAI client and hands out prepared scripts."""

    def __init__(self, *scripts):
        self.scripts, self.asked = list(scripts), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=self.parse))

    def parse(self, **request):
        self.asked.append([dict(m) for m in request["messages"]])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=self.scripts.pop(0)))])


@pytest.mark.parametrize("text,spoils", [
    ("The road to Dublin is long...", True), ("Dublin's fair city...", True), ("A black pool, by the river...", False),
    ("Doubling back...", False)])
def test_spoilers(text, spoils):
    assert spoils_answer(text, DUBLIN) is spoils


def test_a_spoiled_script_is_sent_back_with_the_reason():
    writer = Writer(SPOILED, GOOD)
    assert write_script(DUBLIN, client=writer) == GOOD
    assert "Clue 5 gives away the name" in writer.asked[1][-1]["content"]


def test_it_gives_up_instead_of_publishing_a_bad_script():
    with pytest.raises(RuntimeError, match="exactly 5 clues"):
        write_script(DUBLIN, client=Writer(None, script("Only one clue, that is not enough..."), script("Still just one clue here...")))


def test_demo_clues_never_give_the_answer_away():
    for city in all_destinations():
        assert find_problems(demo_script(city), city) == [], city.name
