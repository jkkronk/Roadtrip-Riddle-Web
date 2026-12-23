"""Audio plumbing: decoding, laying clips on a timeline and mixing with music."""
import os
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


def trim_silence(samples, threshold=0.008, keep=0.06):
    """Cut the dead air that speech services leave around a clip, so that pauses are ours to choose."""
    loud = np.flatnonzero(np.abs(samples) > threshold)
    if not len(loud):
        return samples
    pad = int(keep * RATE)
    return samples[max(0, loud[0] - pad):loud[-1] + pad]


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
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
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
