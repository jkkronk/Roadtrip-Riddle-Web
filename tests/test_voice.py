import base64
import io
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from quiz import audio, sound, voice as voices
from quiz.audio import RATE, decode, lay_out, trim_silence
from quiz.voice import ElevenLabsVoice, Line, OpenAIVoice, OwnVoice, SilentVoice, VoiceError, choose_voice, matches_script, record
from quiz.words import align, spoken_words, syllables

LINE = "Where in the world do ducks have their own nest?"


def beep(seconds=0.5, volume=0.5):
    return (np.sin(np.arange(int(RATE * seconds)) * 0.06) * volume).astype(np.float32)


def quiet(seconds):
    return np.zeros(int(RATE * seconds), np.float32)


def as_wav(samples):
    data = io.BytesIO()
    with wave.open(data, "wb") as file:
        file.setparams((1, 2, RATE, 0, "NONE", ""))
        file.writeframes((samples * 32767).astype("<i2").tobytes())
    return data.getvalue()


class Studio:
    """Stands in for the OpenAI client. Says the prepared transcripts one after another."""

    def __init__(self, *transcripts, lengths=()):
        self.transcripts, self.lengths, self.spoken, self.directed = list(transcripts), list(lengths), [], []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        self.audio = SimpleNamespace(speech=SimpleNamespace(create=self.speech))

    def create(self, **request):
        self.directed.append(request["messages"][0]["content"])
        sample = beep(self.lengths.pop(0) if self.lengths else 0.5)
        reply = SimpleNamespace(transcript=self.transcripts.pop(0), data=base64.b64encode(as_wav(sample)))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(audio=reply))])

    def speech(self, **request):
        self.spoken.append(request)
        return SimpleNamespace(content=as_wav(beep()))


def test_transcripts_may_differ_in_punctuation_only():
    assert matches_script("where in the world do ducks have their own nest", LINE)
    assert not matches_script("That would be Beijing!", LINE)
    assert not matches_script(f"{LINE} The answer is Beijing, of course.", LINE)


def test_an_answer_instead_of_a_reading_is_recorded_again():
    studio = Studio("That would be Beijing!", LINE)
    assert OpenAIVoice(studio).speak(LINE).seconds > 0.4
    assert studio.transcripts == []


def test_it_never_uses_a_take_that_is_off_script():
    with pytest.raises(VoiceError):
        OpenAIVoice(Studio(*["Beijing!"] * 5)).speak(LINE)


def test_a_short_gets_two_takes_and_keeps_the_one_with_the_better_pace():
    studio = Studio(LINE, LINE, lengths=[7.0, 2.2])
    assert OpenAIVoice(studio).speak(LINE, "hook").seconds == pytest.approx(2.2, abs=0.2)
    assert "disbelief" in studio.directed[0]


def test_speech_models_still_work_while_they_exist():
    studio = Studio()
    assert OpenAIVoice(studio, model="gpt-4o-mini-tts").speak(LINE).seconds > 0.4
    assert studio.spoken[0]["input"] == LINE


# ElevenLabs


def elevenlabs(monkeypatch, *answers):
    """Answer the requests one after another with a status, or with the text that is said."""
    asked, answers = [], list(answers)

    def post(url, json, **options):
        asked.append(json)
        answer = answers.pop(0)
        if isinstance(answer, int):
            return SimpleNamespace(status_code=answer, text="no such model")
        times = [i * 0.05 for i in range(len(answer))]
        return SimpleNamespace(status_code=200, json=lambda: {
            "audio_base64": base64.b64encode(as_wav(np.concatenate([quiet(0.5), beep(3)]))).decode(),
            "alignment": {"characters": list(answer), "character_start_times_seconds": [0.54 + t for t in times],
                          "character_end_times_seconds": [0.59 + t for t in times]}})
    monkeypatch.setattr(voices.requests, "post", post)
    return asked


def test_elevenlabs_is_directed_and_tells_when_words_are_said(monkeypatch):
    asked = elevenlabs(monkeypatch, LINE)
    take = ElevenLabsVoice("key").speak(LINE, "hook")
    assert asked[0]["text"] == f"[excited] {LINE}" and asked[0]["model_id"] == "eleven_v3"
    assert [word for word, _, _ in take.words] == LINE.split()
    # Half a second of silence was cut from the start, so the words come earlier too.
    assert take.words[0][1] == pytest.approx(0.08, abs=0.02)
    assert take.words[1][1] == pytest.approx(0.08 + 6 * 0.05, abs=0.02)


def test_elevenlabs_falls_back_to_the_older_model(monkeypatch):
    asked = elevenlabs(monkeypatch, 400, LINE)
    ElevenLabsVoice("key").speak(LINE, "hook")
    assert asked[1]["model_id"] == "eleven_multilingual_v2" and asked[1]["text"] == LINE


def test_a_model_that_was_asked_for_is_not_replaced(monkeypatch):
    elevenlabs(monkeypatch, 400)
    with pytest.raises(VoiceError, match="no such model"):
        ElevenLabsVoice("key", model="eleven_v4").speak(LINE)


def test_timings_that_do_not_fit_the_line_are_ignored(monkeypatch):
    elevenlabs(monkeypatch, "Something else entirely")
    assert ElevenLabsVoice("key").speak(LINE).words == []


# Recording


def test_record_returns_takes_in_order_with_every_word():
    short, long = record(SilentVoice(), [Line("a", "One two."), Line("b", "One two three four five six.")])
    assert short.seconds < long.seconds
    assert [word for word, _, _ in long.words] == ["One", "two", "three", "four", "five", "six."]


def test_all_lines_are_equally_loud():
    class Uneven(SilentVoice):
        name = "uneven"

        def speak(self, line, mood="game"):
            return voices.Take(beep(1.5, 0.05 if "soft" in line else 0.8))
    soft, loud = record(Uneven(), [Line("a", "soft words here"), Line("b", "shouted words here")])
    assert audio.loudness(soft.samples) == pytest.approx(audio.loudness(loud.samples), abs=1)


def test_your_own_recordings(tmp_path):
    (tmp_path / "hook.wav").write_bytes(as_wav(np.concatenate([quiet(1), beep(2)])))
    own = OwnVoice(tmp_path)
    take, = record(own, [Line("hook", LINE, "hook")])
    assert take.seconds == pytest.approx(2, abs=0.15) and len(take.words) == 10
    with pytest.raises(VoiceError, match=r'clue-1.wav  "Look around."'):
        record(own, [Line("hook", LINE), Line("clue-1", "Look around.")])


def test_choosing_a_voice(monkeypatch):
    with pytest.raises(VoiceError, match="ELEVENLABS_API_KEY"):
        choose_voice("elevenlabs")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "x")
    assert choose_voice().name == "elevenlabs"
    assert choose_voice("silent").name == "silent"


# The time of every word


@pytest.mark.parametrize("word,count", [("ducks", 1), ("1755,", 5), ("2000", 3), ("28", 3), ("MGM's", 3), ("Lisbon!", 2), ("the", 1)])
def test_syllables(word, count):
    assert abs(syllables(word) - count) <= 1


def test_pauses_fall_between_the_right_words():
    said = np.concatenate([beep(0.8), quiet(0.4), beep(1.0)])
    words = align(said, "Under its streets, Medusa's head is there.")
    assert [word for word, _, _ in words] == spoken_words("Under its streets, Medusa's head is there.")
    streets, medusa = words[2], words[3]
    assert streets[2] == pytest.approx(0.8, abs=0.05) and medusa[1] == pytest.approx(1.2, abs=0.05)
    assert all(a[2] <= b[1] + 1e-6 and a[1] < a[2] for a, b in zip(words, words[1:]))
    assert words[-1][2] == pytest.approx(2.2, abs=0.05)


def test_words_get_a_time_whatever_the_sound():
    for samples in (quiet(0), quiet(1), beep(0.05), np.random.default_rng(1).normal(0, 0.1, RATE).astype(np.float32)):
        assert len(align(samples, "One two three")) == 3
    assert align(beep(), "...") == []


# Sound


def test_silence_is_trimmed():
    padded = np.concatenate([quiet(1), beep(), quiet(1)])
    trimmed, cut = trim_silence(padded, with_start=True)
    assert len(trimmed) < RATE and cut == pytest.approx(1, abs=0.06)


def test_the_marks_match_the_track():
    clips = [beep(0.5), beep(1.0)]
    track, marks = lay_out(clips, [1.0, 2.0], lead=0.6)
    assert marks == [pytest.approx((0.6, 1.1), abs=0.01), pytest.approx((2.1, 3.1), abs=0.01)]
    assert len(track) / RATE == pytest.approx(5.1, abs=0.02)


def test_decode_reads_what_ffmpeg_reads():
    assert len(decode(as_wav(beep()))) == pytest.approx(RATE * 0.5, rel=0.02)


def test_the_finished_sound_has_the_loudness_of_the_platforms(tmp_path):
    music = sound.music(8, [1, 2, 3], 4, 6) * 0.2
    effects = sound.effects(8, [1, 2, 3, 6], [1], [4, 5], 6) * 0.2
    assert music.shape == effects.shape == (8 * RATE, 2)
    audio.master(music + effects, tmp_path / "mix.wav")
    report = audio.subprocess.run([audio.ffmpeg(), "-hide_banner", "-nostats", "-i", tmp_path / "mix.wav", "-af",
                                   "ebur128=peak=true:framelog=quiet", "-f", "null", "-"], capture_output=True, text=True).stderr
    assert float(audio.re.findall(r"I:\s+(-?[\d.]+) LUFS", report)[-1]) == pytest.approx(-14, abs=1.2)
    assert float(audio.re.findall(r"Peak:\s+(-?[\d.]+) dBFS", report)[-1]) <= -0.5


def test_silence_stays_silent(tmp_path):
    audio.master(np.zeros((RATE, 2), np.float32), tmp_path / "mix.wav")
    assert np.abs(decode(tmp_path / "mix.wav")).max() == 0


def test_the_music_holds_its_breath_before_the_answer():
    music = sound.music(12, [1, 2, 3], 6, 9)

    def level(a, b):
        return np.sqrt(np.mean(music[int(a * RATE):int(b * RATE)] ** 2))
    assert level(6, 9) < 0.75 * level(3, 6) < level(9, 11.5)
