"""What is known about a city, from Wikipedia, so that clues are checked against something."""
import logging
import re

import requests

from quiz.destinations import USER_AGENT, normalise
from quiz.geo import distance_m

log = logging.getLogger(__name__)

WIKIPEDIA = "https://en.wikipedia.org/w/api.php"
BORING = re.compile(r"references|see also|notes|further reading|external links|bibliography|climate|twin|sister|"
                    r"demographics|administ|gallery|citations|sources", re.I)


class Facts:
    """The text of an article, and where it is."""

    def __init__(self, text, url=""):
        self.text, self.url = text, url
        self._bare = normalise(text)

    def confirm(self, quote):
        """Whether a quote really is in the text. Parts may have been left out with '...'."""
        parts = [normalise(part) for part in re.split(r"\.\.\.|…", quote)]
        parts = [part for part in parts if part]
        return bool(parts) and sum(map(len, parts)) >= 20 and all(part in self._bare for part in parts)


def shorten(article, per_section=1100, most=18_000):
    """The introduction and the start of every section that might hold a good story."""
    sections = re.split(r"\n==+ *(.+?) *==+\n", "\n" + article)
    kept = [sections[0].strip()[:4000]]
    for title, body in zip(sections[1::2], sections[2::2]):
        body = body.strip()
        if body and not BORING.search(title):
            kept.append(f"{title}: {body[:per_section].rsplit('. ', 1)[0]}.")
    return "\n\n".join(kept)[:most]


def look_up(destination):
    """The facts for a city, or None if there is no article that is certainly about it."""
    titles = [destination.name, f"{destination.name}, {destination.country}", f"{destination.name} City"]
    for title in titles:
        try:
            response = requests.get(WIKIPEDIA, timeout=20, headers={"User-Agent": USER_AGENT}, params={
                "action": "query", "prop": "extracts|coordinates|info", "titles": title, "explaintext": 1,
                "redirects": 1, "inprop": "url", "format": "json", "formatversion": 2})
            response.raise_for_status()
            page = response.json()["query"]["pages"][0]
        except (requests.RequestException, KeyError, IndexError, ValueError) as error:
            log.warning("Wikipedia did not answer: %s", type(error).__name__)
            return None
        place = (page.get("coordinates") or [None])[0]
        # 'Split' and 'Nice' are also other things, and there are many places called Valencia.
        if page.get("extract") and place and distance_m((place["lat"], place["lon"]), destination.point) < 60_000:
            return Facts(shorten(page["extract"]), page.get("fullurl", ""))
    log.warning("No Wikipedia article found for %s", destination.label)
    return None
