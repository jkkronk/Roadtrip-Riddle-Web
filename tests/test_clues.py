from types import SimpleNamespace

import pytest

from quiz import facts
from quiz.clues import Clue, Guess, Script, demo_script, examples, find_problems, short_problems, spoils_answer, unproven, write_script
from quiz.destinations import all_destinations, find
from quiz.facts import Facts

DUBLIN = find("Dublin")
LISBON = find("Lisbon")


def script(*texts, short=None):
    return Script(clues=[Clue(text=text, explanation="Because.") for text in texts], short=short or examples()["Dublin"])


GOOD = script(*(f"This is a fine clue about something, number {n}..." for n in range(5)))
SPOILED = script(*(f"This is a fine clue about something, number {n}..." for n in range(4)), "We are off to Dublin's fair city...")


class Writer:
    """Stands in for the OpenAI client. Hands out prepared scripts, and guesses what it is told to."""

    def __init__(self, *scripts, guesses=()):
        self.scripts, self.guesses, self.asked, self.played = list(scripts), list(guesses), [], []
        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=self.parse))

    def parse(self, **request):
        if request["response_format"] is Guess:
            self.played.append(request["messages"][-1]["content"])
            answer = Guess(city=self.guesses.pop(0) if self.guesses else "Dublin")
        else:
            self.asked.append([dict(m) for m in request["messages"]])
            answer = self.scripts.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=answer))])


@pytest.mark.parametrize("text,spoils", [
    ("The road to Dublin is long...", True), ("Dublin's fair city...", True), ("A black pool, by the river...", False),
    ("Doubling back...", False)])
def test_spoilers(text, spoils):
    assert spoils_answer(text, DUBLIN) is spoils


def test_a_spoiled_script_is_sent_back_with_the_reason():
    writer = Writer(SPOILED, GOOD)
    assert write_script(DUBLIN, client=writer) == (GOOD, [])
    assert "Clue 5 gives away the name" in writer.asked[1][-1]["content"]


def test_it_gives_up_instead_of_publishing_a_bad_script():
    short = script("Only one clue, that is not enough...")
    with pytest.raises(RuntimeError, match="exactly 5 clues"):
        write_script(DUBLIN, attempts=3, client=Writer(None, short, short))


def test_the_clues_are_tried_out_by_somebody_who_does_not_know_the_answer():
    writer = Writer(GOOD, GOOD, guesses=["Cork", "Dublin", "Dublin", "Dublin"])
    chosen, doubts = write_script(DUBLIN, client=writer)
    assert chosen is GOOD and doubts == []
    assert "still answered Cork" in writer.asked[1][-1]["content"]
    assert not any("Dublin" in played for played in writer.played)


def test_doubts_that_remain_are_passed_on():
    writer = Writer(*[GOOD] * 2, guesses=["Cork"] * 4)
    _, doubts = write_script(DUBLIN, attempts=2, client=writer)
    assert len(doubts) == 2 and all("Cork" in doubt for doubt in doubts)


def test_claims_need_proof_from_the_article():
    article = Facts("Dublin Zoo opened in 1831. The lion Slats, the first mascot of MGM, was born there in 1919.")
    assert article.confirm("the first mascot of MGM, was born there in 1919")
    assert article.confirm("The lion Slats ... was born there in 1919")
    assert not article.confirm("Slats was a very famous lion indeed")
    assert not article.confirm("") and not article.confirm("lion")
    assert len(unproven(GOOD, article)) == 10
    assert unproven(GOOD, None) == []
    proven = GOOD.model_copy(deep=True)
    proven.short.hook_evidence = "Dublin Zoo opened in 1831."
    assert len(unproven(proven, article)) == 9


@pytest.mark.parametrize("change,complaint", [
    ({"hook": "This is a hook that just goes on and on without ever stopping at all."}, "The hook must have at most 10 words"),
    ({"hook": "Dublin is a black pool."}, "The hook gives away the name"),
    ({"hook": "The capital of Ireland is a pool."}, "The hook gives away the country"),
    ({"caption": "Did you know it was Dublin?"}, "The caption gives away"),
    ({"hashtags": ["VisitDublin2026"]}, "hashtag gives away"),
    ({"clues": examples()["Dublin"].clues[:2]}, "exactly 3 clues"),
])
def test_rules_for_the_short(change, complaint):
    problems = short_problems(examples()["Dublin"].model_copy(update=change), DUBLIN)
    assert any(complaint in problem for problem in problems), problems


def test_scripts_without_a_key_follow_the_rules_too():
    assert set(examples()) <= {city.name for city in all_destinations()}
    for city in all_destinations():
        assert find_problems(demo_script(city), city) == [], city.name


# Wikipedia


def wikipedia(monkeypatch, pages):
    asked = []

    def get(url, params, **options):
        asked.append(params["titles"])
        page = pages.get(params["titles"], {"missing": True})
        return SimpleNamespace(status_code=200, headers={}, raise_for_status=lambda: None,
                               json=lambda: {"query": {"pages": [page]}})
    monkeypatch.setattr(facts.requests, "get", get)
    return asked


def article(text, lat, lng):
    return {"extract": text, "coordinates": [{"lat": lat, "lon": lng}], "fullurl": "https://en.wikipedia.org/x"}


def test_it_finds_the_right_split(monkeypatch):
    split = find("Split")
    asked = wikipedia(monkeypatch, {"Split": {"extract": "Split may refer to many things."},
                                    "Split, Croatia": article("Split is a city with a palace.", split.lat, split.lng)})
    assert "palace" in facts.look_up(split).text
    assert asked == ["Split", "Split, Croatia"]


def test_a_namesake_far_away_is_not_used(monkeypatch):
    wikipedia(monkeypatch, {"Lisbon": article("Lisbon is a town in Ohio.", 40.77, -80.77)})
    assert facts.look_up(LISBON) is None


def test_it_waits_as_long_as_wikipedia_asks(monkeypatch):
    wikipedia(monkeypatch, {"Lisbon": article("Lisbon is a capital.", LISBON.lat, LISBON.lng)})
    waits, answer, busy = [], facts.requests.get, ["18", "7"]

    def get(url, **options):
        if not busy:
            return answer(url, **options)
        response = facts.requests.Response()
        response.status_code, response.headers["Retry-After"] = 429, busy.pop(0)
        return response
    monkeypatch.setattr(facts.requests, "get", get)
    monkeypatch.setattr(facts.time, "sleep", waits.append)
    assert facts.look_up(LISBON).text == "Lisbon is a capital."
    assert waits == [18, 7]
    busy.append("3600")
    assert facts.look_up(LISBON) is None and len(waits) == 2


def test_no_answer_from_wikipedia_is_not_the_end(monkeypatch):
    def refuse(*args, **options):
        raise facts.requests.ConnectionError("blocked")
    monkeypatch.setattr(facts.requests, "get", refuse)
    assert facts.look_up(LISBON) is None


def test_long_articles_are_shortened_to_the_good_parts():
    text = "Intro.\n\n\n== History ==\n" + "Old story. " * 400 + "\n\n\n== Climate ==\nIt rains.\n\n\n== Food ==\nSoup is eaten."
    short = facts.shorten(text)
    assert "History: Old story." in short and "Food: Soup" in short
    assert "rains" not in short and len(short) < 1500
