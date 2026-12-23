import base64
import io
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from quiz.audio import RATE, decode, lay_out, trim_silence
from quiz.voice import OpenAIVoice, SilentVoice, VoiceError, choose_voice, matches_script, record

LINE = "Where in the world do ducks have their own nest?"


def beep(seconds=0.5):
    return (np.sin(np.arange(int(RATE * seconds)) * 0.06) * 0.5).astype(np.float32)


def as_wav(samples):
    data = io.BytesIO()
    with wave.open(data, "wb") as file:
        file.setparams((1, 2, RATE, 0, "NONE", ""))
        file.writeframes((samples * 32767).astype("<i2").tobytes())
    return data.getvalue()


class Studio:
    """Stands in for the OpenAI client. Says the prepared transcripts one after another."""

    def __init__(self, *transcripts):
        self.transcripts, self.spoken = list(transcripts), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        self.audio = SimpleNamespace(speech=SimpleNamespace(create=self.speech))

    def create(self, **request):
        audio = SimpleNamespace(transcript=self.transcripts.pop(0), data=base64.b64encode(as_wav(beep())))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(audio=audio))])

    def speech(self, **request):
        self.spoken.append(request)
        return SimpleNamespace(content=as_wav(beep()))


def test_transcripts_may_differ_in_punctuation_only():
    assert matches_script("where in the world do ducks have their own nest", LINE)
    assert not matches_script("That would be Beijing!", LINE)
    assert not matches_script(f"{LINE} The answer is Beijing, of course.", LINE)


def test_an_answer_instead_of_a_reading_is_recorded_again():
    studio = Studio("That would be Beijing!", LINE)
    assert OpenAIVoice(studio).speak(LINE)
    assert studio.transcripts == []


def test_it_never_uses_a_take_that_is_off_script():
    with pytest.raises(VoiceError):
        OpenAIVoice(Studio(*["Beijing!"] * 4)).speak(LINE)


def test_speech_models_still_work_while_they_exist():
    studio = Studio()
    assert OpenAIVoice(studio, model="gpt-4o-mini-tts").speak(LINE)
    assert studio.spoken[0]["input"] == LINE


def test_record_returns_samples_in_order():
    short, long = record(SilentVoice(), ["One two.", "One two three four five six."])
    assert len(short) < len(long)
    sound, = record(OpenAIVoice(Studio(LINE)), [LINE])
    assert len(sound) == pytest.approx(RATE * 0.5, rel=0.15)


def test_choosing_a_voice(monkeypatch):
    with pytest.raises(VoiceError, match="ELEVENLABS_API_KEY"):
        choose_voice("elevenlabs")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "x")
    assert choose_voice().name == "elevenlabs"
    assert choose_voice("silent").name == "silent"


def test_silence_is_trimmed():
    padded = np.concatenate([np.zeros(RATE), beep(), np.zeros(RATE)]).astype(np.float32)
    assert len(trim_silence(padded)) < RATE


def test_the_marks_match_the_track():
    clips = [beep(0.5), beep(1.0)]
    track, marks = lay_out(clips, [1.0, 2.0], lead=0.6)
    assert marks == [pytest.approx((0.6, 1.1), abs=0.01), pytest.approx((2.1, 3.1), abs=0.01)]
    assert len(track) / RATE == pytest.approx(5.1, abs=0.02)


def test_decode_reads_what_ffmpeg_reads():
    assert len(decode(as_wav(beep()))) == pytest.approx(RATE * 0.5, rel=0.02)
