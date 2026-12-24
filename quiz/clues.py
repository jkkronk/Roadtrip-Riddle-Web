"""Writing the riddle: five clues for the game on the site, and the script of the short video."""
import json
import logging
import os
import re
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field

from quiz.destinations import is_correct, normalise

log = logging.getLogger(__name__)

CLUE_COUNT = 5
SHORT_CLUES = 3
INTRO = "Road trip riddle time! Where are we going?"
DEFAULT_MODEL = "gpt-5.6-sol"
EVIDENCE = "The sentence in the article that proves it, copied word for word"


class Clue(BaseModel):
    text: str = Field(description="What the host says out loud. One or two sentences, ending with '...'")
    explanation: str = Field(description="One or two sentences for the results page that explain the clue. "
                                         "May name the city.")
    evidence: str = Field("", description=EVIDENCE)


class ShortClue(BaseModel):
    text: str = Field(description="What the host says. At most 16 words")
    tag: str = Field(description="The clue in one to three words, at most 18 letters, for a road sign")
    evidence: str = Field("", description=EVIDENCE)


class Short(BaseModel):
    """The script of the vertical video."""
    hook: str = Field(description="The first sentence of the video, also shown in large letters. At most 10 words")
    hook_evidence: str = Field("", description=EVIDENCE)
    clues: list[ShortClue] = Field(description=f"Exactly {SHORT_CLUES} clues, from hard to easy")
    payoff: str = Field(description="One last surprising fact, said after the city has been named. At most 16 words")
    payoff_evidence: str = Field("", description=EVIDENCE)
    title: str = Field(description="Title of the post, at most 60 characters")
    caption: str = Field(description="Text of the post, at most 140 characters, ending with a question to the viewers")
    hashtags: list[str] = Field(description="Three to five hashtags without the #")


class Script(BaseModel):
    """What the model is asked to write."""
    clues: list[Clue] = Field(description=f"Exactly {CLUE_COUNT} clues for the game, from hardest to easiest")
    short: Short


@lru_cache(maxsize=1)
def examples():
    """Shorts written by hand, by city. They show the model what is wanted, and star in the demo."""
    data = json.loads((Path(__file__).parent / "examples.json").read_text(encoding="utf-8"))
    return {entry["city"]: Short(**entry["short"]) for entry in data}


INSTRUCTIONS = f"""
You write "Roadtrip Riddle": viewers watch a drive into a mystery city and have to name it from the
clues of the host. You write two things about the city you are given: the clues for the daily game
on the website, and the script of a short vertical video for TikTok, Instagram Reels and YouTube Shorts.

THE SHORT VIDEO
It lasts under 30 seconds and people decide within two of them whether to swipe on. So:
- hook: a statement about the city that makes people think "wait, what?". A contradiction, a record, a
  strange fact. Never a greeting, never "Can you guess", never "Did you know". No invented numbers
  such as "99% fail". It must not give the city away.
- {SHORT_CLUES} clues, worth 3, 2 and 1 points. The first is a real story that few connect with the city. The
  second rings a bell for people who travel. The third is something almost everybody knows about it.
- One idea per clue. Something you can picture: an object, an animal, a person doing something. No lists of
  dates, no "known for its rich history", no "vibrant", "bustling", "nestled", "iconic" or "hidden gem".
- payoff: a fact that is even better once you know the answer. People repeat it to their friends.
- Write the way people talk. Short words, short sentences, contractions. A dry joke is better than a pun.
  Not a single exclamation mark.
- tag: how a road sign would put the clue.
- title and caption: make people curious and get them to comment on how many clues they needed. No spoilers.

THE GAME
Exactly {CLUE_COUNT} clues, and players score more the earlier they name the city. Difficulty falls steadily:
1. Very hard. Obscure history, etymology or a lateral hint. Only an expert would get it.
2. Hard. A lesser-known person, dish, event or invention.
3. Medium. Something a well-travelled person would connect.
4. Easy. Something widely known, wrapped in a riddle.
5. Very easy. The most famous thing about the city, so that nearly everybody gets it.
Written for the ear, one or two short sentences each, playful. Speak as "we" on the road. End every
clue with "...". Do not number them. Do not repeat the clues of the short video word for word.

RULES FOR BOTH
- Every fact must be true and specific to this city. If you are given an article, use only facts that are in
  it, and copy the sentence that proves each one into the evidence field, word for word. Without an article,
  leave evidence empty and use only facts you are certain of.
- Never say the city's name, a translation of it, or a word built from it, except in explanations. Never
  use it in a hashtag either. Name or give away the country only in the last two clues of the game and the
  last clue of the short video.
""".strip()


def spoils_answer(text, destination):
    """Whether a text contains the city's name or one of its aliases as a word."""
    words = [normalise(w) for w in re.split(r"[^\w']+", re.sub(r"['’]s\b", "", text))]
    for spelling in destination.spellings:
        target = [normalise(w) for w in re.split(r"[^\w']+", spelling)]
        if any(words[i:i + len(target)] == target for i in range(len(words) - len(target) + 1)):
            return True
    return False


def _words(text):
    return len(re.findall(r"[\w'’,.-]*\w[\w'’,.-]*", text))


def short_problems(short, destination):
    problems = []
    if len(short.clues) != SHORT_CLUES:
        problems.append(f"The short video must have exactly {SHORT_CLUES} clues, not {len(short.clues)}.")
    lines = [("The hook", short.hook, 10), ("The payoff", short.payoff, 16),
             *((f"Clue {n} of the short video", clue.text, 16) for n, clue in enumerate(short.clues, 1))]
    for name, text, most in lines:
        if not 3 <= _words(text) <= most:
            problems.append(f"{name} must have at most {most} words, not {_words(text)}.")
    for n, clue in enumerate(short.clues, 1):
        if not 2 <= len(clue.tag) <= 18:
            problems.append(f"The tag of clue {n} of the short video must have at most 18 letters.")
    hidden = [("The hook", short.hook), ("The title", short.title), ("The caption", short.caption),
              *((f"Clue {n} of the short video", f"{c.text} {c.tag}") for n, c in enumerate(short.clues, 1))]
    problems += [f"{name} gives away the name of the city." for name, text in hidden if spoils_answer(text, destination)]
    names = [normalise(spelling) for spelling in destination.spellings]
    if any(name in normalise(tag) for tag in short.hashtags for name in names):
        problems.append("A hashtag gives away the name of the city.")
    country = destination.country
    if country and country != destination.name:
        for name, text in [hidden[0], *hidden[3:5]]:
            if re.search(rf"\b{re.escape(country)}\b", text, re.I):
                problems.append(f"{name} gives away the country too early.")
    if len(short.title) > 90 or len(short.caption) > 220:
        problems.append("The title may have 60 characters and the caption 140.")
    return problems


def find_problems(script, destination):
    """What is wrong with a script, in words the model can act on."""
    problems = []
    if len(script.clues) != CLUE_COUNT:
        problems.append(f"There must be exactly {CLUE_COUNT} clues for the game, not {len(script.clues)}.")
    for number, clue in enumerate(script.clues, 1):
        if spoils_answer(clue.text, destination):
            problems.append(f"Clue {number} gives away the name of the city.")
        if not 20 <= len(clue.text) <= 400:
            problems.append(f"Clue {number} must be one or two sentences.")
    problems += short_problems(script.short, destination)
    return problems


def unproven(script, facts):
    """Claims whose proof cannot be found in the article."""
    if facts is None:
        return []
    short = script.short
    claims = [("The hook", short.hook_evidence), ("The payoff", short.payoff_evidence),
              *((f"Clue {n} of the short video", c.evidence) for n, c in enumerate(short.clues, 1)),
              *((f"Clue {n} of the game", c.evidence) for n, c in enumerate(script.clues, 1))]
    return [f"{name}: the evidence is not in the article. Use a fact that is, and copy the sentence exactly."
            for name, quote in claims if not facts.confirm(quote)]


class Guess(BaseModel):
    city: str = Field(description="The one city that fits best")


def guess(clues, client):
    """What somebody who only hears these clues would answer."""
    completion = client.chat.completions.parse(
        model=os.environ.get("OPENAI_MODEL") or DEFAULT_MODEL, response_format=Guess,
        messages=[{"role": "system", "content": "You are a viewer of a geography quiz. Name the city in the clues."},
                  {"role": "user", "content": "\n".join(f"- {clue}" for clue in clues)}])
    answer = completion.choices[0].message.parsed
    return answer.city if answer else ""


def try_out(script, destination, client):
    """
    Let somebody who does not know the answer play, and see whether the clues work.

    :return: problems with the clues, like `find_problems`
    """
    short = script.short
    problems = []
    final = guess([short.hook, *(clue.text for clue in short.clues)], client)
    if not is_correct(final, destination):
        problems.append(f"With all clues of the short video, a test player still answered {final or 'nothing'}. "
                        "The last clue has to settle it.")
    final = guess([clue.text for clue in script.clues], client)
    if not is_correct(final, destination):
        problems.append(f"With all clues of the game, a test player still answered {final or 'nothing'}. "
                        "The last clue has to settle it.")
    return problems


def _prompt(destination, facts):
    hidden = {"hook_evidence": True, "payoff_evidence": True, "clues": {"__all__": {"evidence"}}}
    shown = "\n\n".join(f"{city}:\n{short.model_dump_json(exclude=hidden)}"
                        for city, short in examples().items() if city != destination.name)
    ending = f" The drive ends at {destination.landmark}." if destination.landmark else ""
    article = f"\n\nThe article to take the facts from:\n<article>\n{facts.text}\n</article>" if facts else ""
    return [{"role": "system", "content": f"{INSTRUCTIONS}\n\nShort videos that worked well (evidence left out):\n\n{shown}"},
            {"role": "user", "content": f"The city is {destination.label}.{ending}{article}"}]


def write_script(destination, attempts=4, client=None, facts=None):
    """
    Have the model write everything that is said, and send it back if it breaks a rule or if the clues do not work.

    :param facts: the `Facts` to check against, if there are any
    :return: (script, doubts). Doubts are for a person to look at: claims without proof, clues that do not
             lead to the city. A script that breaks a rule is never returned.
    """
    if client is None:
        from openai import OpenAI
        client = OpenAI(timeout=180)
    messages, best, problems = _prompt(destination, facts), None, []
    for _ in range(attempts):
        completion = client.chat.completions.parse(model=os.environ.get("OPENAI_MODEL") or DEFAULT_MODEL,
                                                   messages=messages, response_format=Script)
        script = completion.choices[0].message.parsed
        if script is None:
            problems = ["The model declined to write the clues."]
            continue
        problems = find_problems(script, destination)
        if not problems:
            problems = unproven(script, facts) + try_out(script, destination, client)
            if best is None or len(problems) < len(best[1]):
                best = script, problems
            if not problems:
                break
        log.warning("Rewriting the script: %s", " ".join(problems))
        messages += [{"role": "assistant", "content": script.model_dump_json()},
                     {"role": "user", "content": "Fix this and send everything again: " + " ".join(problems)}]
    if best is None:
        raise RuntimeError("Could not get a usable script. " + " ".join(problems))
    return best


def _demo_short(destination, landmark, country):
    """Placeholder script for a city without a hand-written one."""
    letters = len(normalise(destination.name))
    half = "north" if destination.lat >= 0 else "south"
    return Short(
        hook="Nobody told the driver where this road ends.",
        clues=[ShortClue(text=f"It lies {abs(destination.lat):.0f} degrees {half} of the equator.",
                         tag=f"{abs(destination.lat):.0f}° {half}"),
               ShortClue(text=f"There are {letters} letters on the sign, and the first is {destination.name[0]}.",
                         tag=f"{letters} letters"),
               ShortClue(text=f"We're stopping at {landmark}{country}.", tag="Final stop")],
        payoff="That was a demo. Real clues come with an OpenAI key.",
        title="Where does this road end?", caption="Three clues, one city. How many did you need?",
        hashtags=["geography", "guessthecity", "travelquiz"])


def demo_script(destination):
    """Placeholder clues for trying the app without an API key."""
    country = f" in {destination.country}" if destination.country not in ("", destination.name) else ""
    letters = len(normalise(destination.name))
    landmark = destination.landmark
    if not landmark or spoils_answer(landmark, destination):
        landmark = "the main square"
    lines = [
        ("We are rolling out of the countryside, and nobody has told the driver the address...",
         "The first clue is always the hardest one."),
        (f"Count along with me: the name on the sign has {letters} letters...",
         f"{destination.name} has {letters} letters."),
        (f"We are heading for latitude {abs(destination.lat):.0f} {'north' if destination.lat >= 0 else 'south'}...",
         "Latitude tells you how far a city is from the equator."),
        (f"The sign says it starts with a {destination.name[0]}. Somebody is getting warm...",
         f"{destination.name} starts with {destination.name[0]}."),
        (f"We are pulling up at {landmark}{country}. Last chance to guess...",
         "The final clue is meant to give it away."),
    ]
    short = examples().get(destination.name) or _demo_short(destination, landmark, country)
    return Script(clues=[Clue(text=text, explanation=explanation) for text, explanation in lines], short=short)
