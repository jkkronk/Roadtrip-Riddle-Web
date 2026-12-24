"""The cities the game can drive to, and the rules for matching a player's guess."""
import json
import os
import random
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import requests

from quiz.geo import distance_m

DESTINATIONS_FILE = Path(__file__).with_name("destinations.json")
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
# Says nothing about who runs this. Wikipedia and OpenStreetMap like to know whom to write to, so it can be set.
USER_AGENT = os.environ.get("RR_USER_AGENT") or "street-quiz/2.0"

# Letters that NFKD does not split into a base letter plus an accent.
_SPECIAL_LETTERS = str.maketrans({"ø": "o", "ł": "l", "đ": "d", "ß": "ss", "æ": "ae", "œ": "oe", "ı": "i"})


@dataclass(frozen=True)
class Destination:
    """A city and the spot in it where the drive ends."""
    name: str
    lat: float
    lng: float
    country: str = ""
    landmark: str = ""
    aliases: list = field(default_factory=list, hash=False)
    height: float = 0.0  # metres, for landmarks so tall that you have to step back to see them

    @property
    def point(self):
        return self.lat, self.lng

    @property
    def label(self):
        """Name with country, unless the city is its own country."""
        return f"{self.name}, {self.country}" if self.country and self.country != self.name else self.name

    @property
    def spellings(self):
        return [self.name, *self.aliases]

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


@lru_cache(maxsize=1)
def all_destinations():
    with open(DESTINATIONS_FILE, encoding="utf-8") as file:
        return tuple(Destination.from_dict(entry) for entry in json.load(file))


def normalise(text):
    """Reduce a city name to bare letters and digits: 'Saint-Pétersbourg ' -> 'stpetersbourg'."""
    text = unicodedata.normalize("NFKD", str(text).lower().translate(_SPECIAL_LETTERS))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"\bsaint\b", "st", text)
    return "".join(c for c in text if c.isalnum())


def edit_distance(a, b):
    """Levenshtein distance, counting a swap of two neighbouring letters as one edit."""
    previous, current = None, list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        before, previous, current = previous, current, [i]
        for j, cb in enumerate(b, 1):
            cost = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb))
            if before is not None and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                cost = min(cost, before[j - 2] + 1)
            current.append(cost)
    return current[-1]


def _typo_allowance(word):
    return 0 if len(word) < 5 else 1 if len(word) < 9 else 2


def find(name):
    """The known destination with exactly this name or alias, or None."""
    wanted = normalise(name)
    if not wanted:
        return None
    for destination in all_destinations():
        if wanted in map(normalise, destination.spellings):
            return destination
    return None


def is_correct(guess, answer):
    """
    Whether a guess names the answer, allowing for accents, aliases and small typos.

    'City, Country' is accepted too. A typo is not forgiven when the guess is the
    exact name of a different city.
    """
    candidates = {normalise(guess), normalise(guess.split(",")[0])} - {""}
    accepted = {normalise(s) for s in answer.spellings}
    if candidates & accepted:
        return True
    known = find(guess)
    if known is not None and known.name != answer.name:
        return False
    return any(0 < edit_distance(c, a) <= _typo_allowance(a) for c in candidates for a in accepted)


def warmth(guess, answer):
    """How near a wrong guess is: 'hot', 'warm', 'cold', or None if the city is unknown."""
    known = find(guess) or find(guess.split(",")[0])
    if known is None:
        return None
    km = distance_m(known.point, answer.point) / 1000
    return "hot" if km < 800 else "warm" if km < 3000 else "cold"


def pick_random(exclude=()):
    """A random destination, avoiding recently used names for as long as there is a choice."""
    avoid = {normalise(name) for name in exclude}
    fresh = [d for d in all_destinations() if normalise(d.name) not in avoid]
    return random.choice(fresh or all_destinations())


def lookup(name):
    """
    Resolve a city name to a destination.

    Known cities use the coordinates shipped with the app. Anything else is
    geocoded, taking the most prominent *city* so that 'Athens' style
    mix-ups with small towns abroad do not happen.
    """
    known = find(name)
    if known is not None:
        return known

    response = requests.get(
        NOMINATIM_URL,
        params={"q": name, "format": "jsonv2", "addressdetails": 1, "namedetails": 1,
                "featureType": "city", "limit": 5, "accept-language": "en"},
        headers={"User-Agent": USER_AGENT},
        timeout=15,
    )
    response.raise_for_status()
    places = response.json()
    if not places:
        raise ValueError(f"No city called '{name}' was found")
    place = max(places, key=lambda p: float(p.get("importance") or 0))
    names = place.get("namedetails") or {}
    city = names.get("name:en") or place.get("name") or name.split(",")[0].strip()
    aliases = {names.get("name"), name.split(",")[0].strip(), place.get("name")} - {None, "", city}
    return Destination(name=city, lat=float(place["lat"]), lng=float(place["lon"]),
                       country=(place.get("address") or {}).get("country", ""), aliases=sorted(aliases))
