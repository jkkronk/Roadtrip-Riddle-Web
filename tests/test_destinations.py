import pytest

from quiz import destinations
from quiz.destinations import all_destinations, find, is_correct, lookup, pick_random, warmth


def test_the_list_is_clean():
    names = [d.name for d in all_destinations()]
    assert len(names) == len(set(names)) > 100
    for d in all_destinations():
        assert -90 < d.lat < 90 and -180 <= d.lng <= 180 and d.landmark, d.name


def test_every_city_is_its_own_answer_and_nobody_elses():
    cities = all_destinations()
    for city in cities:
        assert is_correct(city.name, city), city.name
        assert is_correct(city.label, city), city.label
        mixed_up = [other.name for other in cities if other is not city and is_correct(city.name, other)]
        assert not mixed_up, city.name


@pytest.mark.parametrize("guess,city", [
    ("dublin", "Dublin"), ("  DUBLIN ", "Dublin"), ("Dublín", "Dublin"), ("Dubln", "Dublin"),
    ("Dublin, Ireland", "Dublin"), ("sao paulo", "São Paulo"), ("Zurich", "Zürich"), ("Zuerich", "Zürich"),
    ("NYC", "New York"),
])
def test_forgiving_spelling(guess, city):
    assert is_correct(guess, find(city))


@pytest.mark.parametrize("guess,city", [("", "Dublin"), ("Berlin", "Dublin"), ("Ireland", "Dublin"), ("Rio", "Rome"),
                                        ("d", "Dublin"), ("Lyon", "London")])
def test_wrong_answers_stay_wrong(guess, city):
    assert not is_correct(guess, find(city))


def test_warmth():
    dublin = find("Dublin")
    assert warmth("London", dublin) == "hot"
    assert warmth("Rome", dublin) == "warm"
    assert warmth("Tokyo", dublin) == "cold"
    assert not warmth("Qwertyuiop", dublin)


def test_recent_cities_are_not_repeated():
    everything = [d.name for d in all_destinations()]
    assert pick_random(everything[1:]).name == everything[0]
    assert pick_random(everything) is not None  # after a full round it starts over


class Reply:
    status_code = 200

    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


def test_lookup_uses_the_list_first():
    assert lookup("lisbon").name == "Lisbon"


def test_lookup_takes_the_most_important_place(monkeypatch):
    """Issue 18: the first hit for a name is not always the famous one."""
    def place(importance, country, lat):
        return {"lat": str(lat), "lon": "10.0", "importance": importance, "name": "Testville",
                "display_name": f"Testville, {country}", "address": {"country": country, "city": "Testville"}}
    monkeypatch.setattr(destinations.requests, "get",
                        lambda *a, **k: Reply([place(0.3, "Nowhere", 1), place(0.8, "Somewhere", 2)]))
    found = lookup("Testville")
    assert (found.country, found.lat) == ("Somewhere", 2.0)


def test_lookup_of_nonsense(monkeypatch):
    monkeypatch.setattr(destinations.requests, "get", lambda *a, **k: Reply([]))
    with pytest.raises(ValueError):
        lookup("Qwertyuiop")
