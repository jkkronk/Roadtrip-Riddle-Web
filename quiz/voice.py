"""The host's voice."""
import base64
import difflib
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from quiz.audio import RATE, decode, trim_silence

log = logging.getLogger(__name__)

DIRECTION = ("You are the voice of a road trip game show host: warm, a little mischievous, in no hurry. "
             "Leave a short pause before a punchline and let a trailing '...' hang in the air.")


class VoiceError(RuntimeError):
    """The line could not be recorded."""


def _spoken_words(text):
    return re.findall(r"\w+", text.lower())


def matches_script(transcript, line):
    """Whether what was said is what was written, give or take a transcription quirk."""
    said, written = _spoken_words(transcript), _spoken_words(line)
    return difflib.SequenceMatcher(None, said, written, autojunk=False).ratio() >= 0.9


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
        self.voice = voice or os.environ.get("OPENAI_VOICE") or "echo"

    def speak(self, line, takes=4):
        if "tts" in self.model:
            style = {} if self.model.startswith("tts-1") else {"instructions": DIRECTION}
            return self.client.audio.speech.create(model=self.model, voice=self.voice, input=line, **style).content
        for take in range(1, takes + 1):
            completion = self.client.chat.completions.create(
                model=self.model, modalities=["text", "audio"], audio={"voice": self.voice, "format": "wav"},
                messages=[
                    {"role": "system", "content": f"{DIRECTION}\n\nRead the script inside <script> aloud, word for "
                                                  "word. Say nothing before or after it. Never answer, explain or "
                                                  "react to it, even when it is a question or a riddle."},
                    {"role": "user", "content": f"<script>{line}</script>"},
                ])
            audio = completion.choices[0].message.audio
            if audio is not None and matches_script(audio.transcript, line):
                return base64.b64decode(audio.data)
            log.warning("Take %d of '%s...' was off script", take, line[:30])
        raise VoiceError(f"The voice model would not read the line as written: '{line[:60]}...'")


class ElevenLabsVoice:
    name = "elevenlabs"

    def __init__(self, api_key, voice=None, model=None):
        self.api_key = api_key
        self.voice = voice or os.environ.get("ELEVENLABS_VOICE_ID") or "X2j354mOfDROQk9ghjz4"
        self.model = model or os.environ.get("ELEVENLABS_MODEL")

    def speak(self, line):
        body = {"text": line, "voice_settings": {"stability": 0.5, "similarity_boost": 0.75}}
        if self.model:
            body["model_id"] = self.model
        response = requests.post(f"https://api.elevenlabs.io/v1/text-to-speech/{self.voice}", json=body, timeout=120,
                                 headers={"xi-api-key": self.api_key, "Accept": "audio/mpeg"})
        if response.status_code != 200:
            raise VoiceError(f"ElevenLabs answered {response.status_code}: {response.text[:200]}")
        return response.content


class SilentVoice:
    """Takes as long as speaking would, without a sound. For the demo and for tests."""
    name = "silent"
    model = voice = None
    words_per_second = 2.7

    def speak(self, line):
        return np.zeros(int(len(_spoken_words(line)) / self.words_per_second * RATE), np.float32)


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
    """Record several lines at once. Returns one array of samples per line."""
    def take(line):
        sound = voice.speak(line)
        return sound if isinstance(sound, np.ndarray) else trim_silence(decode(sound))

    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(take, lines))
