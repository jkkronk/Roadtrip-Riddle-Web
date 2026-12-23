"""Picture sources that need no network: a folder of your own photos, and a drawn demo road."""
import math
import random
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from quiz.geo import Route, bearing, offset
from quiz.imagery.base import ImageryError, Provider, Shot


class PictureFolder(Provider):
    """Uses the pictures in a folder, in name order. Good for dashcam footage."""
    name = "folder"
    needs_route = False

    def __init__(self, folder, credit="", fov=90.0):
        super().__init__()
        self.folder, self.credit, self.fov = Path(folder), credit, fov
        files = [f for f in self.folder.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]
        self.files = sorted(files, key=lambda f: [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", f.name)])
        if len(self.files) < 2:
            raise ImageryError(f"Need at least two pictures in {folder}")

    def scout(self, route, distances, look_at=None):
        picks = np.linspace(0, len(self.files) - 1, min(len(distances), len(self.files))).round().astype(int)
        spots = [route.at(d) if route else (0.0, 0.0) for d in np.linspace(0, route.length if route else 0, len(picks))]
        return [Shot(*spot, heading=0.0, along=i * 20.0, source=self.files[pick].name, fov=self.fov)
                for i, (pick, spot) in enumerate(zip(picks, spots))]

    def fetch(self, shot):
        return cv2.imread(str(self.folder / shot.source))


class DemoRoad(Provider):
    """
    Draws a road that starts in the countryside and ends in a city.

    It lets the whole app run, videos included, without any API key.
    """
    name = "demo"
    credit = "Drawn demo road"
    size = 1280, 560
    view = 92.0

    @staticmethod
    def find_route(start, end):
        """A gently winding line, because there is no map to ask."""
        points, heading = [end], bearing(end, start)
        for step in range(90):
            points.append(offset(points[-1], heading + 38 * math.sin(step / 7) + 22 * math.sin(step / 3), 100))
        return Route(points[::-1])

    def scout(self, route, distances, look_at=None):
        # The road is drawn straight ahead even where the route bends, hence the constant heading.
        first, span = distances[0], max(1.0, distances[-1] - distances[0])
        return [Shot(*route.at(d), heading=0.0, along=d, source=f"{d - first:.1f}/{span:.1f}", fov=self.view)
                for d in distances]

    def fetch(self, shot):
        along, length = map(float, shot.source.split("/"))
        return cv2.cvtColor(np.asarray(draw_road(along, length, self.size, self.view)), cv2.COLOR_RGB2BGR)


def _mix(a, b, t):
    return tuple(int(x + (y - x) * t) for x, y in zip(a, b))


def draw_road(along, length, size=(1280, 560), fov=92.0):
    """One frame of the demo road, seen `along` metres into a drive of `length` metres."""
    scale = 2
    w, h = size[0] * scale, size[1] * scale
    focal = w / 2 / math.tan(math.radians(fov / 2))
    horizon, eye = h * 0.5, 1.9
    progress = along / length
    haze = _mix((250, 214, 170), (247, 190, 160), progress)

    sky = np.linspace(0, 1, int(horizon))[:, None] ** 1.5
    top, bottom = np.array(_mix((92, 160, 206), (70, 104, 170), progress)), np.array(haze)
    gradient = np.repeat((top + (bottom - top) * sky)[:, None, :], w, axis=1)
    ground = np.full((h - int(horizon), w, 3), _mix((150, 170, 96), (146, 142, 134), progress), float)
    image = Image.fromarray(np.vstack([gradient, ground]).astype(np.uint8))
    draw = ImageDraw.Draw(image)

    def project(x, y, z):
        return w / 2 + x / z * focal, horizon + (eye - y) / z * focal

    # Hills far away, and the skyline that the drive is heading for.
    hills = random.Random(7)
    phases = [(hills.uniform(1.5, 5), hills.uniform(0, 6), hills.uniform(0.2, 1)) for _ in range(5)]
    ridge = [(x, horizon - h * 0.035 * (1.6 + sum(a * math.sin(f * x / w * 6 + p) for f, p, a in phases)))
             for x in range(0, w + 20, 20)]
    draw.polygon([(0, horizon + 2), *ridge, (w, horizon + 2)], fill=_mix(haze, (96, 128, 140), 0.55))
    skyline, growth = random.Random(11), 0.25 + progress ** 1.6
    for _ in range(46):
        x, tall = skyline.gauss(0, 0.12) * w * growth, skyline.uniform(0.03, 0.17) * h * growth * 2
        wide = skyline.uniform(0.006, 0.016) * w * growth
        draw.rectangle([w / 2 + x - wide, horizon - tall, w / 2 + x + wide, horizon + 2],
                       fill=_mix(haze, (58, 70, 104), 0.35 + 0.4 * progress * skyline.random()))

    # Road surface, verge and markings.
    near, far = 1.6, 900.0
    for half, colour in ((7.2, (196, 178, 140)), (6.0, (74, 77, 84))):
        draw.polygon([project(-half, 0, near), project(half, 0, near), project(half, 0, far), project(-half, 0, far)],
                     fill=colour)
    for side in (-5.4, 5.4):
        draw.polygon([project(side - .09, 0, near), project(side + .09, 0, near), project(side + .09, 0, far),
                      project(side - .09, 0, far)], fill=(240, 238, 228))
    dash = -(along % 12.0)
    while dash < 260:
        a, b = max(near, dash), dash + 4.5
        if b > near:
            draw.polygon([project(-.1, 0, a), project(.1, 0, a), project(.1, 0, b), project(-.1, 0, b)],
                         fill=(250, 200, 40))
        dash += 12.0

    # Things beside the road sit at fixed places, so they really pass by.
    objects = []
    for slot in range(int(along // 9), int((along + 320) // 9) + 1):
        for side in (-1, 1):
            rng = random.Random(slot * 2 + (side > 0))
            place = slot * 9 + rng.uniform(0, 7)
            z = place - along
            if z > near + 0.8:
                objects.append((z, side, rng, place / length))
    for z, side, rng, built in sorted(objects, key=lambda o: -o[0]):
        fade = min(0.85, (z / 330) ** 0.8)
        if rng.random() < built ** 1.4 * 1.05:  # a building
            inner, depth = side * rng.uniform(10, 13), rng.uniform(6, 9)
            outer, tall = inner + side * rng.uniform(9, 16), rng.uniform(7, 14) * (1 + 1.6 * built ** 3)
            wall = rng.choice([(214, 120, 84), (232, 196, 128), (196, 92, 80), (120, 142, 164), (222, 214, 198)])
            draw.polygon([project(inner, 0, z), project(outer, 0, z), project(outer, tall, z), project(inner, tall, z)],
                         fill=_mix(wall, haze, fade))
            draw.polygon([project(inner, 0, z), project(inner, 0, z + depth), project(inner, tall, z + depth),
                          project(inner, tall, z)], fill=_mix(_mix(wall, (30, 30, 50), 0.35), haze, fade))
            for floor in range(1, int(tall // 3)):
                for column in range(3):
                    x = inner + (outer - inner) * (0.18 + column * 0.27)
                    glass = _mix((60, 74, 96), haze, fade)
                    draw.polygon([project(x, floor * 3, z), project(x + side * 1.4, floor * 3, z),
                                  project(x + side * 1.4, floor * 3 + 1.6, z), project(x, floor * 3 + 1.6, z)], fill=glass)
        elif rng.random() < 0.75:  # a tree
            x, tall = side * rng.uniform(9.5, 24), rng.uniform(4, 8)
            green = _mix(rng.choice([(66, 110, 62), (92, 128, 54), (48, 96, 74)]), haze, fade)
            draw.polygon([project(x - .2, 0, z), project(x + .2, 0, z), project(x + .2, tall * .5, z),
                          project(x - .2, tall * .5, z)], fill=_mix((92, 66, 48), haze, fade))
            for dx, dy, r in ((0, .72, .34), (-.24, .55, .27), (.25, .57, .26)):
                cx, cy = project(x + dx * tall * .6, dy * tall, z)
                radius = r * tall * 0.75 / z * focal
                draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=green)
    image = image.resize(size, Image.LANCZOS)
    grain = np.random.default_rng(int(along)).normal(0, 1.2, (size[1], size[0], 1))
    return Image.fromarray(np.clip(np.asarray(image, float) + grain, 0, 255).astype(np.uint8)).filter(
        ImageFilter.UnsharpMask(1, 40, 2))
