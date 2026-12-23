"""
Music and sound effects for the short video, made from scratch.

Everything is synthesised here, so there is nothing to license and no platform will mute the
video. The music runs at 120 beats per minute: every half second is a beat, and the video
cuts on those beats.
"""
from functools import lru_cache

import numpy as np

from quiz.audio import RATE

BEAT = 0.5
NOTES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def pitch(name):
    """Frequency of a note such as 'A2' or 'F#3'."""
    sharp = "#" in name
    return 440.0 * 2 ** ((NOTES[name[0]] + sharp + 12 * (int(name[-1]) - 4) - 9) / 12)


def _time(seconds):
    return np.arange(int(seconds * RATE), dtype=np.float32) / RATE


def _noise(seconds, seed=0):
    return np.random.default_rng(seed).uniform(-1, 1, int(seconds * RATE)).astype(np.float32)


def band(sound, low=0.0, high=1e9, slope=2.0):
    """Keep only the frequencies between two limits, with soft edges."""
    spectrum = np.fft.rfft(sound)
    f = np.fft.rfftfreq(len(sound), 1 / RATE) + 1e-3
    keep = 1 / (1 + (f / high) ** (2 * slope)) * (1 / (1 + (low / f) ** (2 * slope)) if low else 1)
    return np.fft.irfft(spectrum * np.sqrt(keep), len(sound)).astype(np.float32)


def _saw(frequency, t, detune=0.0):
    """A sawtooth from its first harmonics, so that nothing folds back into the audible range."""
    wave = np.zeros_like(t)
    for shift in ((-detune, detune) if detune else (0.0,)):
        f = frequency * 2 ** (shift / 1200)
        for n in range(1, min(40, int(9000 / f)) + 1):
            wave += np.sin(2 * np.pi * n * f * t + n * shift) / n
    return wave * (0.4 if detune else 0.6)


@lru_cache(maxsize=None)
def kick():
    t = _time(0.32)
    body = np.sin(2 * np.pi * (48 * t + 11 * (1 - np.exp(-t * 32)) / 3.2)) * np.exp(-t * 11)
    return body + 0.25 * band(_noise(0.32, 1), 1500) * np.exp(-t * 260)


@lru_cache(maxsize=None)
def clap():
    t = _time(0.26)
    bursts = sum(np.where(t >= d, np.exp(-(t - d) * (260 if d < 0.02 else 24)), 0) for d in (0, 0.009, 0.019, 0.028))
    return band(_noise(0.26, 2), 900, 6500) * bursts * 0.9


@lru_cache(maxsize=None)
def hat(length=0.05):
    t = _time(length * 3)
    return band(_noise(length * 3, 3), 7500) * np.exp(-t / length * 2.4) * 0.8


@lru_cache(maxsize=None)
def shaker():
    t = _time(0.11)
    return band(_noise(0.11, 9), 4500, 11000) * np.sin(np.pi * np.minimum(1, t / 0.11)) ** 2 * 0.5


@lru_cache(maxsize=None)
def bass(note, length):
    t = _time(length)
    f = pitch(note)
    wave = band(_saw(f, t), 0, 420) * 0.7 + np.sin(2 * np.pi * f * t) * 0.6
    return np.tanh(wave * 1.4) * np.minimum(1, t / 0.006) * np.minimum(1, (length - t) / 0.03) * np.exp(-t * 1.6)


@lru_cache(maxsize=None)
def chord(notes, length, bright=2200):
    """A short, plucked chord."""
    t = _time(length)
    wave = sum(_saw(pitch(n), t, 7) for n in notes)
    dull, sharp = band(wave, 180, 700), band(wave, 180, bright)
    envelope = np.minimum(1, t / 0.004) * np.exp(-t * 5.5)
    return (dull + (sharp - dull) * np.exp(-t * 14)) * envelope * 0.32


@lru_cache(maxsize=None)
def bell(note, length=0.5):
    t = _time(length)
    f = pitch(note)
    ring = np.sin(2 * np.pi * f * t + 1.6 * np.exp(-t * 18) * np.sin(2 * np.pi * f * 3.5 * t))
    return ring * np.exp(-t * 8) * np.minimum(1, t / 0.002) * 0.5


# Effects

@lru_cache(maxsize=None)
def whoosh(length=0.5):
    """A car passing: loudest where the picture cuts, three fifths in."""
    t = _time(length)
    x = t / length
    swell = np.where(x < 0.6, (x / 0.6) ** 2.2, (1 - (x - 0.6) / 0.4) ** 1.6)
    low, high = band(_noise(length, 4), 200, 900), band(_noise(length, 5), 900, 5200)
    return (low * 1.5 + high * swell) * swell * 0.7


@lru_cache(maxsize=None)
def clack():
    """A metal sign that flips into place."""
    t = _time(0.22)
    ring = sum(a * np.sin(2 * np.pi * f * t) * np.exp(-t * d)
               for f, a, d in ((742, 0.5, 38), (1613, 0.35, 48), (2790, 0.25, 60), (4170, 0.15, 75)))
    return ring + band(_noise(0.22, 6), 1200, 8000) * np.exp(-t * 130) * 0.8


@lru_cache(maxsize=None)
def tick(last=False):
    t = _time(0.12)
    f = 1760 if last else 1320
    return (np.sin(2 * np.pi * f * t) * 0.6 + np.sin(2 * np.pi * f * 2.76 * t) * 0.25) * np.exp(-t * 42)


@lru_cache(maxsize=None)
def riser(length):
    """Tension that ends all at once."""
    t = _time(length)
    x = t / length
    dark, light = band(_noise(length, 7), 300, 1500), band(_noise(length, 8), 2500, 9000)
    glide = np.sin(2 * np.pi * np.cumsum(220 * 2 ** (x * 1.6)) / RATE)
    return (dark * (1 - x) + light * x) * x ** 2 * 0.6 + glide * x ** 2.5 * 0.14


@lru_cache(maxsize=None)
def impact():
    t = _time(1.6)
    boom = np.sin(2 * np.pi * (38 * t + 26 * (1 - np.exp(-t * 9)) / 9)) * np.exp(-t * 3.2)
    crash = band(_noise(1.6, 10), 2500) * np.exp(-t * 4.2) * 0.35
    return boom + crash


class Track:
    """A stereo canvas that sounds are painted on."""

    def __init__(self, seconds):
        self.samples = np.zeros((int(round(seconds * RATE)), 2), np.float32)

    def add(self, sound, at, volume=1.0, pan=0.0):
        """:param pan: -1 for left, 1 for right"""
        start = int(round(at * RATE))
        if start < 0:
            sound, start = sound[-start:], 0
        end = min(len(self.samples), start + len(sound))
        if end > start:
            sides = np.sqrt(np.array([1 - pan, 1 + pan], np.float32) / 2) * np.sqrt(2)
            self.samples[start:end] += sound[:end - start, None] * volume * sides


# A minor, F, C, G: two beats of bass and off-beat chords each, two seconds per chord.
CHORDS = [("A1", ("A3", "C4", "E4")), ("F1", ("A3", "C4", "F4")), ("C2", ("G3", "C4", "E4")), ("G1", ("G3", "B3", "D4"))]
MELODY = ["A5", None, "E5", "G5", None, "E5", None, None, "C5", None, "D5", "E5", None, "C5", None, None]


def music(seconds, build, drop, reveal):
    """
    A light groove that grows with every clue, holds its breath for the countdown and lets go at the answer.

    :param build: moments at which something is added
    :param drop: when the countdown starts
    :param reveal: when the answer comes
    """
    track = Track(seconds)
    for number in range(int(np.ceil(seconds / BEAT * 2))):  # eighth notes
        now = number * BEAT / 2
        beat, half = divmod(number, 2)
        root, notes = CHORDS[beat // 4 % 4]
        level = sum(now >= moment - 0.01 for moment in build)
        after = now >= reveal - 0.01
        if drop - 0.01 <= now < reveal - 0.01:
            if not half:
                track.add(bass("A1", 0.4), now, 0.35)
            continue
        if not half:
            track.add(kick(), now, 0.8 if beat % 4 in (0, 2) or after else 0.0)
            if beat % 2 and level >= 1:
                track.add(clap(), now, 0.42)
        if level >= 1 or after:
            track.add(hat(0.05 if half else 0.03), now, 0.16 if half else 0.09, 0.3)
        if level >= 2 or after:
            track.add(shaker(), now + BEAT / 4, 0.16, -0.4)
        pattern = (1, 0, 0, 1, 0, 1, 0, 0)[number % 8]
        if pattern:
            track.add(bass(root, BEAT * 0.7), now, 0.55)
        if half and (beat % 2 or level >= 1):
            track.add(chord(notes, 0.42, 2600 if after else 1500 + 300 * level), now, 0.42, -0.15)
        tune = MELODY[number % 16]
        if tune and (level >= 3 or after):
            track.add(bell(tune), now, 0.16 if after else 0.1, 0.35)
    return track.samples


def effects(seconds, cuts, signs, counts, reveal):
    """
    :param cuts: moments at which the picture changes
    :param signs: moments at which a sign flips
    :param counts: moments of the countdown
    """
    track = Track(seconds)
    for n, cut in enumerate(cuts):
        track.add(whoosh(), cut - 0.3, 0.4, 0.4 if n % 2 else -0.4)
    for sign in signs:
        track.add(clack(), sign, 0.4)
    for count in counts:
        track.add(tick(count is counts[-1]), count, 0.6)
        track.add(tick(), count + BEAT, 0.16)
    if counts:
        track.add(riser(reveal - counts[0]), counts[0], 0.55)
    track.add(impact(), reveal, 0.75)
    return track.samples
