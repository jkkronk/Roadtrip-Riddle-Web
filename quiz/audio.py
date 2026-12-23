"""Audio plumbing: decoding, laying clips on a timeline and mixing with music."""
import os
import re
import shutil
import subprocess
import wave
from functools import lru_cache

import numpy as np

RATE = 44_100


class MediaError(RuntimeError):
    """ffmpeg could not do what it was asked."""


@lru_cache(maxsize=1)
def ffmpeg():
    """Path to ffmpeg: the system's own if there is one, else the copy that comes with imageio-ffmpeg."""
    found = os.environ.get("FFMPEG_BINARY") or shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def run_ffmpeg(*arguments, stdin=None):
    """Run ffmpeg and return what it writes to stdout."""
    result = subprocess.run([ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", *map(str, arguments)],
                            input=stdin, capture_output=True)
    if result.returncode:
        raise MediaError(result.stderr.decode(errors="replace").strip()[-600:] or "ffmpeg failed")
    return result.stdout


def decode(source):
    """Read a sound file (or its bytes) into mono samples between -1 and 1."""
    in_memory = isinstance(source, (bytes, bytearray))
    raw = run_ffmpeg("-i", "pipe:0" if in_memory else source, "-vn", "-ac", 1, "-ar", RATE, "-f", "s16le", "pipe:1",
                     stdin=bytes(source) if in_memory else None)
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768


def duration_of(path):
    """Length of a media file in seconds."""
    raw = run_ffmpeg("-i", path, "-map", "0:a:0", "-ac", 1, "-ar", 8000, "-f", "s16le", "pipe:1")
    return len(raw) / 2 / 8000


def trim_silence(samples, threshold=0.008, keep=0.04, with_start=False):
    """
    Cut the dead air that speech services leave around a clip, so that pauses are ours to choose.

    :param with_start: also return how many seconds were cut from the start
    """
    loud = np.flatnonzero(np.abs(samples) > threshold * max(0.1, np.abs(samples).max(initial=0)) / 0.5)
    if not len(loud):
        return (samples, 0.0) if with_start else samples
    pad = int(keep * RATE)
    start = max(0, loud[0] - pad)
    trimmed = samples[start:loud[-1] + pad]
    return (trimmed, start / RATE) if with_start else trimmed


def through(samples, filters):
    """Run samples through ffmpeg filters. The length stays the same."""
    raw = run_ffmpeg("-f", "f32le", "-ar", RATE, "-ac", 1, "-i", "pipe:0", "-af", filters, "-f", "f32le", "-ar", RATE,
                     "-ac", 1, "pipe:1", stdin=np.asarray(samples, np.float32).tobytes())
    result = np.frombuffer(raw, np.float32)
    return np.pad(result, (0, max(0, len(samples) - len(result))))[:len(samples)].copy()


def loudness(samples):
    """How loud speech is, not counting its pauses, as the usual level in decibels."""
    window = RATE // 20
    if len(samples) < window:
        return -120.0
    level = np.sqrt(np.mean(samples[:len(samples) // window * window].reshape(-1, window) ** 2, axis=1))
    return 20 * np.log10(max(1e-6, float(np.sqrt(np.mean(level[level > level.max() * 0.15] ** 2)))))


def polish(samples, target=-18.0):
    """
    Make a recording sound close and clear on a phone, and as loud as all other lines.

    No rumble, a little less mud, a little more bite, softer hissing, and an even level.
    """
    if not len(samples) or np.abs(samples).max() < 1e-4:
        return samples
    samples = samples * 10 ** ((target - loudness(samples)) / 20)
    samples = through(samples, "highpass=f=80,equalizer=f=280:t=q:w=1:g=-2,equalizer=f=3400:t=q:w=1.2:g=3,"
                               "deesser=i=0.35,acompressor=threshold=-22dB:ratio=3:attack=6:release=110")
    samples = samples * 10 ** ((target - loudness(samples)) / 20)
    fade = min(len(samples) // 2, int(0.006 * RATE))
    samples[:fade] *= np.linspace(0, 1, fade)
    samples[-fade:] *= np.linspace(1, 0, fade)
    return np.tanh(samples * 1.1) / 1.1


def lay_out(clips, pauses, lead=0.6):
    """
    Put clips after each other on a timeline.

    :param pauses: seconds of silence after each clip
    :param lead: seconds of silence before the first
    :return: (samples of the whole track, list of (start, end) seconds per clip)
    """
    marks, pieces, clock = [], [np.zeros(int(lead * RATE), np.float32)], lead
    for clip, pause in zip(clips, pauses, strict=True):
        length = len(clip) / RATE
        marks.append((round(clock, 3), round(clock + length, 3)))
        pieces += [clip, np.zeros(int(pause * RATE), np.float32)]
        clock += length + pause
    return np.concatenate(pieces), marks


def write_wav(samples, path):
    """:param samples: one column per channel, or a single row for mono"""
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1 if samples.ndim == 1 else samples.shape[1])
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())


def mix(voice, music, output, duration):
    """
    Mix the host over the music, turning the music down whenever the host speaks.

    :param voice: wav file with the host
    :param music: music file, looped if it is too short, or None
    """
    if music is None:
        run_ffmpeg("-i", voice, "-t", f"{duration:.3f}", "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", RATE,
                   "-ac", 2, "-c:a", "pcm_s16le", output)
        return
    graph = (
        "[0:a]aformat=channel_layouts=stereo,apad,asplit=2[host][key];"
        f"[1:a]aformat=channel_layouts=stereo,volume=0.5,afade=t=in:d=0.8,"
        f"afade=t=out:st={max(0.0, duration - 2.5):.3f}:d=2.5[bed];"
        "[bed][key]sidechaincompress=threshold=0.02:ratio=9:attack=40:release=650[ducked];"
        "[host][ducked]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-16:TP=-1.5:LRA=11[out]"
    )
    run_ffmpeg("-i", voice, "-stream_loop", -1, "-i", music, "-filter_complex", graph, "-map", "[out]",
               "-t", f"{duration:.3f}", "-ar", RATE, "-c:a", "pcm_s16le", output)


def follow(voice, attack=0.03, release=0.35):
    """How much the host is speaking at each moment, from 0 to 1, rising quickly and falling slowly."""
    step = RATE // 100
    level = np.abs(voice[:len(voice) // step * step].reshape(-1, step)).max(axis=1)
    level = np.minimum(1.0, level / 0.06)
    up, down, current, smooth = 0.01 / attack, 0.01 / release, 0.0, np.zeros(len(level))
    for i, wanted in enumerate(level):
        current += np.clip(wanted - current, -down, up)
        smooth[i] = current
    return np.interp(np.arange(len(voice)) / step, np.arange(len(level)), smooth).astype(np.float32)


def master(samples, path, target=-14.0, peak=-1.0):
    """Write a finished mix at the loudness the video platforms play everything at, without clipping."""
    raw = f"{path}.raw.wav"
    write_wav(samples / max(1.0, np.abs(samples).max(initial=0) / 0.98), raw)
    try:
        measured = subprocess.run([ffmpeg(), "-hide_banner", "-nostats", "-i", raw, "-af", "ebur128=framelog=quiet", "-f",
                                   "null", "-"], capture_output=True, text=True, errors="replace").stderr
        found = re.findall(r"I:\s+(-?[\d.]+) LUFS", measured)
        gain = min(20.0, target - float(found[-1])) if found and float(found[-1]) > -60 else 0.0
        # Sampling four times as often lets the limiter catch peaks between two samples.
        run_ffmpeg("-i", raw, "-af", f"volume={gain:.2f}dB,aresample={4 * RATE},alimiter=limit={10 ** (peak / 20):.4f}:"
                                     f"attack=4:release=60:level=0,aresample={RATE}", "-c:a", "pcm_s16le", path)
    finally:
        os.remove(raw)
