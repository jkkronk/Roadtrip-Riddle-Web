"""Writing the riddle: five clues about a city, from cryptic to obvious."""
import logging
import os
import re

from pydantic import BaseModel, Field

from quiz.destinations import normalise

log = logging.getLogger(__name__)

CLUE_COUNT = 5
INTRO = "Road trip riddle time! Where are we going?"
DEFAULT_MODEL = "gpt-5.6-sol"


class Clue(BaseModel):
    text: str = Field(description="What the host says out loud. One or two sentences, ending with '...'")
    explanation: str = Field(description="One or two sentences for the results page that explain the clue. "
                                         "May name the city.")


class Script(BaseModel):
    """What the model is asked to write."""
    clues: list[Clue] = Field(description=f"Exactly {CLUE_COUNT} clues, from hardest to easiest")


INSTRUCTIONS = f"""
You write for a daily game show. Players watch a drive into a mystery city while the host reads
{CLUE_COUNT} clues, and they score more the earlier they name the city.

Write exactly {CLUE_COUNT} clues in English about the city you are given.

Difficulty must fall steadily:
1. Very hard. Obscure history, etymology or a lateral hint. Only an expert would get it.
2. Hard. A lesser-known person, dish, event or invention.
3. Medium. Something a well-travelled person would connect.
4. Easy. Something widely known, wrapped in a pun or riddle.
5. Very easy. The most famous thing about the city, so that nearly everybody gets it.

Style: written for the ear, one or two short sentences each, playful, with wordplay, rhyme or a pun
where it comes naturally. Speak as "we" on the road. End every clue with "...".

Rules:
- Every fact must be true and specific to this city. Leave out anything you are unsure of.
- Never say the city's name, a translation of it, or a word built from it. The country may first be
  named or given away in clue 4.
- Do not number the clues or say "first clue"; the game does that.

Examples of the tone:
Paris: "Amid cafés and boulevards, we are heading for the heart of a nation famed for romance and revolution..."
Beijing: "Seek a city where ducks are famously roasted. The duck even has its own Bird's Nest here..."
Mumbai: "The traffic never stops the dabbawalas from delivering, and neither will it stop us..."
""".strip()


def spoils_answer(text, destination):
    """Whether a text contains the city's name or one of its aliases as a word."""
    words = [normalise(w) for w in re.split(r"[^\w']+", re.sub(r"['’]s\b", "", text))]
    for spelling in destination.spellings:
        target = [normalise(w) for w in re.split(r"[^\w']+", spelling)]
        if any(words[i:i + len(target)] == target for i in range(len(words) - len(target) + 1)):
            return True
    return False


def find_problems(script, destination):
    """What is wrong with a script, in words the model can act on."""
    problems = []
    if len(script.clues) != CLUE_COUNT:
        problems.append(f"There must be exactly {CLUE_COUNT} clues, not {len(script.clues)}.")
    for number, clue in enumerate(script.clues, 1):
        if spoils_answer(clue.text, destination):
            problems.append(f"Clue {number} gives away the name of the city.")
        if not 20 <= len(clue.text) <= 400:
            problems.append(f"Clue {number} must be one or two sentences.")
    return problems


def write_script(destination, attempts=3, client=None):
    """Have the model write the clues, sending them back if they break a rule."""
    if client is None:
        from openai import OpenAI
        client = OpenAI(timeout=120)
    ending = f" The drive ends at {destination.landmark}." if destination.landmark else ""
    messages = [{"role": "system", "content": INSTRUCTIONS},
                {"role": "user", "content": f"The city is {destination.label}.{ending}"}]
    problems = []
    for _ in range(attempts):
        completion = client.chat.completions.parse(model=os.environ.get("OPENAI_MODEL") or DEFAULT_MODEL,
                                                   messages=messages, response_format=Script)
        script = completion.choices[0].message.parsed
        if script is None:
            problems = ["The model declined to write the clues."]
            continue
        problems = find_problems(script, destination)
        if not problems:
            return script
        log.warning("Rewriting clues: %s", " ".join(problems))
        messages += [{"role": "assistant", "content": script.model_dump_json()},
                     {"role": "user", "content": "Fix this and send all clues again: " + " ".join(problems)}]
    raise RuntimeError("Could not get usable clues. " + " ".join(problems))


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
    return Script(clues=[Clue(text=text, explanation=explanation) for text, explanation in lines])
