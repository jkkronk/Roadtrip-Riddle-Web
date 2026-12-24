"""Type, signs and encoding: what the videos are put together with. The drive itself comes from `quiz.camera`."""
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from quiz.audio import MediaError, ffmpeg

FPS = 30
FONT = Path(__file__).with_name("assets") / "Overpass.ttf"


YELLOW, BLACK, WHITE, GREEN, RED = (255, 205, 0), (20, 20, 20), (255, 255, 255), (0, 104, 71), (200, 16, 30)


@lru_cache(maxsize=256)
def font(size, weight=900):
    face = ImageFont.truetype(str(FONT), size)
    face.set_variation_by_axes([weight])
    return face


def wrap(text, face, width):
    lines = [""]
    for word in text.split():
        longer = f"{lines[-1]} {word}".strip()
        if face.getlength(longer) <= width or not lines[-1]:
            lines[-1] = longer
        else:
            lines.append(word)
    return lines


def fit(text, width, height, largest, smallest=26, weight=900, leading=1.12):
    """The largest type in which a text fits a box: (font, lines, distance between lines)."""
    for size in range(largest, smallest, -2):
        face = font(size, weight)
        lines = wrap(text, face, width)
        if len(lines) * size * leading <= height and max(map(face.getlength, lines)) <= width:
            break
    return face, lines, size * leading


class Sticker:
    """A picture with transparency that is laid over video frames."""

    def __init__(self, image, position):
        """:param position: of the top left corner"""
        rgba = np.asarray(image.convert("RGBA"), np.float32)
        self.x, self.y = position
        self.alpha = rgba[..., 3:] / 255
        self.colour = rgba[..., 2::-1] * self.alpha

    def put_on(self, frame, opacity=1.0, dx=0, dy=0, scale=(1.0, 1.0)):
        """:param scale: width and height, measured from the middle of the sticker"""
        if opacity <= 0 or min(scale) <= 0.02:
            return
        colour, alpha = self.colour, self.alpha
        h, w = alpha.shape[:2]
        x, y = self.x + dx, self.y + dy
        if scale != (1.0, 1.0):
            size = max(1, round(w * scale[0])), max(1, round(h * scale[1]))
            colour, alpha = cv2.resize(colour, size), cv2.resize(alpha, size)[..., None]
            x, y = round(x + (w - size[0]) / 2), round(y + (h - size[1]) / 2)
            w, h = size
        left, top = max(0, x), max(0, y)
        right, bottom = min(frame.shape[1], x + w), min(frame.shape[0], y + h)
        if top >= bottom or left >= right:
            return
        cut = slice(top - y, bottom - y), slice(left - x, right - x)
        area = frame[top:bottom, left:right]
        area[:] = (area * (1 - alpha[cut] * opacity) + colour[cut] * opacity + 0.5).astype(np.uint8)


def credit_sticker(text, frame_size, size=None, margin=14):
    """The picture credit, which has to stay readable in the corner of every frame."""
    size = size or max(12, frame_size[1] // 48)
    face = font(size, 600)
    left, top, right, bottom = face.getbbox(text)
    pad = size // 2
    label = Image.new("RGBA", (right - left + pad * 2, bottom - top + pad * 2), (20, 20, 20, 150))
    ImageDraw.Draw(label).text((pad - left, pad - top), text, font=face, fill=(255, 255, 255, 235))
    return Sticker(label, (frame_size[0] - label.width - margin, frame_size[1] - label.height - margin))


def in_order(work, count, workers=None):
    """Compute numbered frames in parallel and hand them out one after another, only a few ahead."""
    workers = workers or max(2, os.cpu_count() or 2)
    with ThreadPoolExecutor(workers) as pool:
        waiting, following = [], 0
        try:
            while waiting or following < count:
                while following < count and len(waiting) < workers + 2:
                    waiting.append(pool.submit(work, following))
                    following += 1
                yield waiting.pop(0).result()
        finally:
            for job in waiting:
                job.cancel()


def encode(frames, audio, output, size, fps, crf=24, max_rate="3200k", preset="veryfast", sound_rate="160k"):
    """Encode BGR frames and a sound file into an mp4 that browsers can start playing right away."""
    partial = str(output) + ".part.mp4"
    process = subprocess.Popen(
        [ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "pipe:0",
         "-i", str(audio), "-map", "0:v", "-map", "1:a",
         "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
         "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
         "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-maxrate", max_rate, "-bufsize", "16M",
         "-g", str(fps * 2), "-c:a", "aac", "-b:a", sound_rate, "-ar", "48000", "-movflags", "+faststart", partial],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for frame in frames:
            process.stdin.write(frame.tobytes())
        process.stdin.close()
    except BrokenPipeError:
        pass
    except BaseException:
        process.kill()
        process.wait()
        raise
    errors = process.stderr.read().decode(errors="replace")
    if process.wait():
        raise MediaError(f"Encoding failed: {errors.strip()[-600:]}")
    os.replace(partial, output)


def render_drive(drive, audio, output, credits=(), size=(1280, 720), progress=None):
    """
    Render the video that is played in the browser.

    :param credits: who took the pictures, one text per scene
    """
    fps = FPS
    total = int(round(drive.duration * fps))
    stickers = [credit_sticker(text, size) if text else None for text in credits]

    def draw(number):
        frame = drive.frame(number / fps, size)
        sticker = stickers[drive.scenes.index(drive.scene_at(number / fps))] if stickers else None
        if sticker:
            sticker.put_on(frame)
        if progress and number % fps == 0:
            progress(number, total)
        return frame

    encode(in_order(draw, total), audio, output, size, fps)


def halftone(image, size=(1600, 640), cell=11, angle=22.5):
    """
    A picture as coarse printed dots: black on transparent, for the front page.

    It hints at today's road without giving away a readable street sign.
    """
    height, width = image.shape[:2]
    scale = max(size[0] / width, size[1] / height)
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    top, left = (image.shape[0] - size[1]) // 2, (image.shape[1] - size[0]) // 2
    grey = cv2.cvtColor(image[top:top + size[1], left:left + size[0]], cv2.COLOR_BGR2GRAY)
    grey = cv2.createCLAHE(3.0, (6, 6)).apply(grey)
    grey = cv2.GaussianBlur(grey, (0, 0), cell * 0.35).astype(np.float32) / 255

    y, x = np.mgrid[0:size[1], 0:size[0]].astype(np.float32)
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    u, v = (x * c + y * s) / cell, (y * c - x * s) / cell
    screen = (2 + np.cos(2 * np.pi * u) + np.cos(2 * np.pi * v)) / 4  # 1 in the middle of a dot, 0 between dots
    paper = np.clip(grey * 1.15 - 0.05, 0, 1)
    paper = np.maximum(paper, 1.1 - np.linspace(0, 5, size[1])[:, None])  # dots shrink away at the top edge
    ink = np.clip((screen - paper) * cell * 1.1 + 0.5, 0, 1)
    levels = (ink * 15).round().astype(np.uint8)  # 16 shades of transparency keep the file small
    picture = Image.fromarray(levels, "P")
    picture.putpalette([0x14, 0x14, 0x14] * 16)
    return picture, bytes(i * 17 for i in range(16))


def save_stills(drive, folder, size=(1280, 720)):
    """The poster shown before the video starts, and the halftone for the front page."""
    first = drive.frame(0.0, size)
    cv2.imwrite(os.path.join(folder, "poster.jpg"), first, [cv2.IMWRITE_JPEG_QUALITY, 82])
    picture, transparency = halftone(first)
    picture.save(os.path.join(folder, "halftone.png"), transparency=transparency, optimize=True)
