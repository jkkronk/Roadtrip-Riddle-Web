"""
Turning still pictures into a drive.

Street pictures are taken every 10 to 40 metres, so showing them one after another
looks like a slide show. Here a virtual camera moves through them instead: between
two pictures it pushes forward at the speed the car would have, turns with the road,
and dissolves from one picture to the next halfway, when both show the same view.
"""
import math
import os
import subprocess
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from quiz.audio import MediaError, ffmpeg
from quiz.geo import angle_diff

FONT = Path(__file__).with_name("assets") / "Overpass.ttf"


def font(size, weight=900):
    face = ImageFont.truetype(str(FONT), size)
    face.set_variation_by_axes([weight])
    return face


def smoothstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


class Drive:
    """The camera's path through a list of shots, sampled at any moment in time."""

    zoom_per_metre = 0.0042
    max_step_zoom = 0.15
    overscan = 1.12  # how much of each picture is kept back for zooming and turning

    def __init__(self, shots, folder, duration, hold=3.0):
        if len(shots) < 2:
            raise ValueError("A drive needs at least two pictures")
        self.shots, self.folder = shots, folder
        self.duration, self.hold = duration, min(hold, duration * 0.2)
        count = len(shots)

        # Headings as one continuous angle, so that 359 -> 1 is a small turn to the right.
        self.actual = np.zeros(count)
        self.actual[0] = shots[0].heading
        for i in range(1, count):
            self.actual[i] = self.actual[i - 1] + angle_diff(shots[i - 1].heading, shots[i].heading)
        kernel = np.array([0.2, 0.6, 0.2])
        self.wanted = np.convolve(np.pad(self.actual, 1, mode="edge"), kernel, mode="valid")

        # A forward step takes one unit of time. Turning on the spot takes as long as the angle needs,
        # and the car slows down over the last few steps.
        steps = np.array([max(0.0, b.along - a.along) for a, b in zip(shots, shots[1:])])
        turns = np.abs(np.diff(self.actual))
        self.turning = steps < 0.5
        time = np.where(self.turning, np.clip(turns / 24, 0.35, 0.9), 1.0)
        slow = min(6, count - 1)
        time[-slow:] *= np.linspace(1.0, 1.7, slow)
        self.arrivals = np.concatenate([[0.0], np.cumsum(time)]) * (duration - self.hold) / time.sum()

        zoom = np.where(self.turning, 0.0, np.log1p(np.minimum(self.max_step_zoom, 0.015 + steps * self.zoom_per_metre)))
        self.depth = np.concatenate([[0.0], np.cumsum(zoom)])
        self._cache = OrderedDict()
        self._levels = {}

    def _level(self, index):
        """Average brightness of a picture, used to even out exposure jumps between cameras."""
        if index not in self._levels:
            image = cv2.imread(os.path.join(self.folder, self.shots[index].file), cv2.IMREAD_REDUCED_GRAYSCALE_8)
            self._levels[index] = float(image.mean()) if image is not None else 128.0
        return self._levels[index]

    def _picture(self, index):
        if index in self._cache:
            self._cache.move_to_end(index)
            return self._cache[index]
        path = os.path.join(self.folder, self.shots[index].file)
        image = cv2.imread(path)
        if image is None:
            raise MediaError(f"Picture {self.shots[index].file} is missing or damaged")
        around = [self._level(i) for i in range(max(0, index - 3), min(len(self.shots), index + 4))]
        gain = (np.mean(around) / max(1.0, self._level(index))) ** 0.7
        soft = cv2.GaussianBlur(image, (0, 0), 1.3)
        image = cv2.addWeighted(image, 1.45 * min(1.25, max(0.8, gain)), soft, -0.45 * min(1.25, max(0.8, gain)), 0)
        self._cache[index] = image
        while len(self._cache) > 3:
            self._cache.popitem(last=False)
        return image

    def _view(self, index, depth, heading, size):
        """Picture `index` as seen by the virtual camera."""
        image = self._picture(index)
        height, width = image.shape[:2]
        out_w, out_h = size
        side = math.tan(math.radians(self.shots[index].fov / 2))  # half the picture's width, one metre ahead
        focal = (width / 2) / side
        widest = min(side, side * height / width * out_w / out_h) / self.overscan
        half = min(widest / math.exp(depth - self.depth[index]), widest * self.overscan)

        room = max(0.0, math.degrees(math.atan(side) - math.atan(half)))
        turn = math.radians(max(-room, min(room, heading - self.actual[index])))
        c, s = math.cos(turn), math.sin(turn)
        per_pixel = half / (out_w / 2)
        to_ray = np.array([[per_pixel, 0, -half], [0, per_pixel, -per_pixel * out_h / 2], [0, 0, 1]])
        rotate = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        to_picture = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
        return cv2.warpPerspective(image, to_picture @ rotate @ to_ray, size,
                                   flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)

    def frame(self, seconds, size):
        """The view at a moment of the drive, as a BGR picture."""
        last = len(self.shots) - 1
        if seconds >= self.arrivals[-1]:
            # Arrived. Keep creeping forward so that the picture does not freeze.
            depth = self.depth[-1] + 0.02 * min(seconds - self.arrivals[-1], 6.0)
            return self._view(last, depth, self.wanted[last], size)
        i = int(np.searchsorted(self.arrivals, seconds, side="right")) - 1
        part = (seconds - self.arrivals[i]) / (self.arrivals[i + 1] - self.arrivals[i])
        depth = self.depth[i] + (self.depth[i + 1] - self.depth[i]) * part
        heading = self.wanted[i] + (self.wanted[i + 1] - self.wanted[i]) * part
        width = 0.7 if self.turning[i] else 0.45
        blend = smoothstep((part - 0.5) / width + 0.5)
        if blend <= 0:
            return self._view(i, depth, heading, size)
        if blend >= 1:
            return self._view(i + 1, depth, heading, size)
        return cv2.addWeighted(self._view(i, depth, heading, size), 1 - blend,
                               self._view(i + 1, depth, heading, size), blend, 0)


class Sticker:
    """A picture with transparency that is laid over video frames."""

    def __init__(self, image, position):
        rgba = np.asarray(image.convert("RGBA"), np.float32)
        self.x, self.y = position
        self.alpha = rgba[..., 3:] / 255
        self.colour = rgba[..., 2::-1]

    def put_on(self, frame, opacity=1.0, dy=0):
        if opacity <= 0:
            return
        h, w = self.alpha.shape[:2]
        y = self.y + dy
        top, bottom = max(0, y), min(frame.shape[0], y + h)
        if top >= bottom:
            return
        alpha = self.alpha[top - y:bottom - y] * opacity
        area = frame[top:bottom, self.x:self.x + w]
        area[:] = (area * (1 - alpha) + self.colour[top - y:bottom - y] * alpha + 0.5).astype(np.uint8)


def credit_sticker(text, frame_size, size=None, margin=14):
    """The picture credit, which has to stay readable in the corner of every frame."""
    size = size or max(12, frame_size[1] // 48)
    face = font(size, 600)
    left, top, right, bottom = face.getbbox(text)
    pad = size // 2
    label = Image.new("RGBA", (right - left + pad * 2, bottom - top + pad * 2), (20, 20, 20, 150))
    ImageDraw.Draw(label).text((pad - left, pad - top), text, font=face, fill=(255, 255, 255, 235))
    return Sticker(label, (frame_size[0] - label.width - margin, frame_size[1] - label.height - margin))


def encode(frames, audio, output, size, fps, crf=24, max_rate="3200k"):
    """Encode BGR frames and a sound file into an mp4 that browsers can start playing right away."""
    partial = str(output) + ".part.mp4"
    process = subprocess.Popen(
        [ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "pipe:0",
         "-i", str(audio), "-map", "0:v", "-map", "1:a",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-maxrate", max_rate, "-bufsize", "8M",
         "-pix_fmt", "yuv420p", "-g", str(fps * 2), "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", partial],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for frame in frames:
            process.stdin.write(frame.tobytes())
        process.stdin.close()
    except BrokenPipeError:
        pass
    except BaseException:
        process.kill()
        raise
    errors = process.stderr.read().decode(errors="replace")
    if process.wait():
        raise MediaError(f"Encoding failed: {errors.strip()[-600:]}")
    os.replace(partial, output)


def render_drive(drive, audio, output, credit="", size=(1280, 720), fps=30, progress=None):
    """Render the video that is played in the browser."""
    total = int(round(drive.duration * fps))
    sticker = credit_sticker(credit, size) if credit else None

    def frames():
        for number in range(total):
            frame = drive.frame(number / fps, size)
            if sticker:
                sticker.put_on(frame)
            if progress and number % fps == 0:
                progress(number, total)
            yield frame

    encode(frames(), audio, output, size, fps)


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
