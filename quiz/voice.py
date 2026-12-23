"""The host's voice: who speaks, how, and when each word is said."""
import base64
import difflib
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import requests

from quiz.audio import RATE, decode, polish, trim_silence
from quiz.words import align, spoken_words, syllables

log = logging.getLogger(__name__)

HOST = ("You are the host of a road trip riddle on TikTok. You sound like a quick-witted friend in the passenger "
        "seat who knows something the others don't: natural, close to the microphone, a smile in the voice. "
        "Never like an advert, an announcer or an audio guide.")


@dataclass(frozen=True)
class Mood:
    """How a line is said."""
    direction: str
    tag: str = ""  # the same for ElevenLabs
    pace: float = 4.6  # syllables per second to aim for


MOODS = {
    "hook": Mood("The very first words of the video. No run-up: start with full energy and a little disbelief, "
                 "as if you just found out. Fast.", "[excited]", 5.4),
    "rules": Mood("Quick and matter-of-fact, almost thrown away.", "", 5.6),
    "clue": Mood("Hand over a secret. Conversational and brisk, and put weight on the one word that matters.",
                 "[mischievously]", 5.0),
    "answer": Mood("The big reveal. Bright, delighted and loud, with the name drawn out a little.", "[excited]", 4.0),
    "payoff": Mood("Leave them with this. Slightly slower, amused, falling at the end.", "[amused]", 4.7),
    "question": Mood("A friendly challenge to the viewer. Quick, rising at the end.", "[curious]", 5.2),
    "game": Mood("Warm, a little mischievous, in no hurry. Leave a short pause before a punchline and let a "
                 "trailing '...' hang in the air.", "", 4.3),
}


class VoiceError(RuntimeError):
    """The line could not be recorded."""


@dataclass
class Line:
    """Something the host says."""
    name: str  # hook, clue-1, ...
    text: str
    mood: str = "game"


@dataclass
class Take:
    """A recording of a line, with the moment (start, end) at which each word is said."""
    samples: np.ndarray
    words: list = field(default_factory=list)  # [[word, start, end], ...]

    @property
    def seconds(self):
        return len(self.samples) / RATE


def _plain(text):
    return re.findall(r"\w+", text.lower())


def match(transcript, line):
    """How much of what was said is what was written, from 0 to 1."""
    return difflib.SequenceMatcher(None, _plain(transcript), _plain(line), autojunk=False).ratio()


def matches_script(transcript, line):
    """Whether what was said is what was written, give or take a transcription quirk."""
    return match(transcript, line) >= 0.9


def pace_of(sound, text):
    """Syllables per second, not counting pauses."""
    window = max(1, RATE // 100)
    loud = np.sqrt(np.convolve(sound ** 2, np.ones(window) / window, mode="same"))[::window]
    speaking = np.count_nonzero(loud > 0.1 * np.percentile(loud, 95)) / 100
    return sum(map(syllables, spoken_words(text))) / max(0.2, speaking)


class OpenAIVoice:
    """
    OpenAI speech.

    OpenAI switches off its dedicated text-to-speech models (tts-1, gpt-4o-mini-tts) on
    6 January 2027, so the default is an audio *chat* model. Those can wander off script,
    or answer a riddle instead of reading it, which is why every take is checked
    against the line it was given.
    """

    name = "openai"

    def __init__(self, client=None, model=None, voice=None):
        if client is None:
            from openai import OpenAI
            client = OpenAI(timeout=120)
        self.client = client
        self.model = model or os.environ.get("OPENAI_VOICE_MODEL") or "gpt-audio-1.5"
        self.voice = voice or os.environ.get("OPENAI_VOICE") or "cedar"

    def _ask(self, line, mood):
        if "tts" in self.model:
            style = {} if self.model.startswith("tts-1") else {"instructions": f"{HOST}\n{mood.direction}"}
            return self.client.audio.speech.create(model=self.model, voice=self.voice, input=line, response_format="wav",
                                                   **style).content, line
        completion = self.client.chat.completions.create(
            model=self.model, modalities=["text", "audio"], audio={"voice": self.voice, "format": "wav"},
            messages=[
                {"role": "system", "content": f"{HOST}\n\nHow to say this line: {mood.direction}\n\nRead the script inside "
                                              "<script> aloud, word for word. Say nothing before or after it. Never "
                                              "answer, explain or react to it, even when it is a question or a riddle."},
                {"role": "user", "content": f"<script>{line}</script>"},
            ])
        audio = completion.choices[0].message.audio
        return (base64.b64decode(audio.data), audio.transcript) if audio is not None else (b"", "")

    def speak(self, line, mood="game", tries=5):
        """Record a line until there are two good takes, and keep the one that has the better pace."""
        wanted, good = MOODS[mood], []
        for number in range(1, tries + 1):
            data, transcript = self._ask(line, wanted)
            if not matches_script(transcript, line):
                log.warning("Take %d of '%s...' was off script", number, line[:30])
                continue
            sound = trim_silence(decode(data))
            good.append((abs(np.log(pace_of(sound, line) / wanted.pace)), sound))
            if len(good) == 2 or mood == "game":
                break
        if not good:
            raise VoiceError(f"The voice model would not read the line as written: '{line[:60]}...'")
        return Take(min(good, key=lambda take: take[0])[1])


class ElevenLabsVoice:
    """ElevenLabs speech, which also tells when each letter is said."""
    name = "elevenlabs"
    url = "https://api.elevenlabs.io/v1/text-to-speech"
    expressive, steady = "eleven_v3", "eleven_multilingual_v2"

    def __init__(self, api_key, voice=None, model=None):
        self.api_key = api_key
        self.voice = voice or os.environ.get("ELEVENLABS_VOICE_ID") or "X2j354mOfDROQk9ghjz4"
        self.chosen = model or os.environ.get("ELEVENLABS_MODEL")
        self.model = self.chosen or self.expressive

    def _ask(self, line, mood):
        directed = self.model.startswith(("eleven_v3", "eleven_v4"))
        body = {"text": f"{mood.tag} {line}".strip() if directed else line, "model_id": self.model,
                "voice_settings": {"stability": 0.5, "similarity_boost": 0.75}}
        if not directed:
            body["voice_settings"].update(stability=0.4, style=0.35, speed=round(min(1.15, max(0.9, mood.pace / 4.6)), 2))
        return requests.post(f"{self.url}/{self.voice}/with-timestamps", json=body, timeout=120,
                             params={"output_format": "mp3_44100_128"}, headers={"xi-api-key": self.api_key})

    def speak(self, line, mood="game"):
        response = self._ask(line, MOODS[mood])
        if response.status_code in (400, 403, 422) and not self.chosen and self.model == self.expressive:
            # Not every account and every voice can use the newest model.
            log.warning("ElevenLabs does not offer %s for this voice, using %s", self.expressive, self.steady)
            self.model = self.steady
            response = self._ask(line, MOODS[mood])
        if response.status_code != 200:
            raise VoiceError(f"ElevenLabs answered {response.status_code}: {response.text[:200]}")
        answer = response.json()
        sound = decode(base64.b64decode(answer["audio_base64"]))
        words = self._timings(answer.get("alignment"), line)
        trimmed, cut = trim_silence(sound, with_start=True)
        return Take(trimmed, [[w, max(0.0, a - cut), max(0.0, b - cut)] for w, a, b in words])

    @staticmethod
    def _timings(alignment, line):
        """When each word is said, from the times of its letters, or nothing if they do not fit the line."""
        if not alignment:
            return []
        letters = "".join(alignment["characters"])
        spans = zip(alignment["character_start_times_seconds"], alignment["character_end_times_seconds"], strict=True)
        times, position, words = list(spans), 0, []
        bare = re.sub(r"\[[^\]]*\]", lambda m: " " * len(m.group()), letters)
        for word in spoken_words(line):
            position = bare.find(word, position)
            if position < 0 or position + len(word) > len(times):
                return []
            words.append([word, times[position][0], times[position + len(word) - 1][1]])
            position += len(word)
        return words


class OwnVoice:
    """Your own voice, from a folder with one recording per line: hook.wav, clue-1.wav, ..."""
    name = "own"
    model = None
    kinds = (".wav", ".m4a", ".mp3", ".aac", ".flac", ".ogg", ".mp4")

    def __init__(self, folder):
        self.voice = self.folder = Path(folder)

    def file_for(self, line):
        for kind in self.kinds:
            if (self.folder / f"{line.name}{kind}").is_file():
                return self.folder / f"{line.name}{kind}"
        return None

    def check(self, lines):
        missing = [line for line in lines if not self.file_for(line)]
        if missing:
            raise VoiceError("These recordings are missing in " + str(self.folder) + ":\n" + "\n".join(
                f"  {line.name}.wav  \"{line.text}\"" for line in missing))


class SilentVoice:
    """Takes as long as speaking would, without a sound. For the demo and for tests."""
    name = "silent"
    model = voice = None

    def speak(self, line, mood="game"):
        words, clock = [], 0.0
        for word in spoken_words(line):
            end = clock + syllables(word) / MOODS[mood].pace
            words.append([word, clock, end])
            clock = end + (0.18 if word[-1] in ".,:;?!…" else 0.02)
        return Take(np.zeros(int(words[-1][2] * RATE) if words else 0, np.float32), words)


def choose_voice(name="auto"):
    """'elevenlabs', 'openai', 'silent', or 'auto' for ElevenLabs when it has a key and OpenAI otherwise."""
    key = os.environ.get("ELEVENLABS_API_KEY")
    if name == "auto":
        name = "elevenlabs" if key else "openai"
    if name == "elevenlabs":
        if not key:
            raise VoiceError("ELEVENLABS_API_KEY is not set")
        return ElevenLabsVoice(key)
    if name == "openai":
        return OpenAIVoice()
    if name == "silent":
        return SilentVoice()
    raise VoiceError(f"Unknown voice '{name}'")


def record(voice, lines):
    """Record several lines at once. Returns one `Take` per line, evenly loud and with the time of every word."""
    if isinstance(voice, OwnVoice):
        voice.check(lines)

    def one(line):
        if isinstance(voice, OwnVoice):
            take = Take(trim_silence(decode(voice.file_for(line)), threshold=0.02))
        else:
            take = voice.speak(line.text, line.mood)
        if not take.words:
            take.words = align(take.samples, line.text)
        if voice.name != "silent":
            take.samples = polish(take.samples)
        take.words = [[w, round(float(a), 3), round(float(b), 3)] for w, a, b in take.words]
        return take

    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(one, lines))
