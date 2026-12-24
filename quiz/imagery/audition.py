"""
Looking at a scene before it gets the part.

What a collection knows about its pictures (place, direction, size) does not say whether they are
any good. Some are burnt out, some were taken by a car whose roof fills half the picture, and some
show nothing but motorway. A few small pictures are enough to find out.
"""
import math

import cv2
import numpy as np

from quiz.camera import SIGHT, find_bonnet, steady_lines, structure

LOOKS = 5  # pictures per scene


def _ramp(value, none, full):
    """0 at `none`, 1 at `full` and in between in between."""
    return float(np.clip((value - none) / (full - none), 0, 1))


def judge(views, fov, sphere=False):
    """
    How good a scene looks: (mark from 0 for unusable to 1, share of the height above the car itself).

    :param views: a few pictures from all over the scene, as the camera will see them
    :param fov: how many degrees they show from left to right
    """
    views = [cv2.resize(v, (320, round(320 * v.shape[0] / v.shape[1])), interpolation=cv2.INTER_AREA) for v in views]
    views = [v for v in views if v.shape == views[0].shape]
    if not views:
        return 0.0, 1.0
    height, width = views[0].shape[:2]
    grey = np.array([cv2.cvtColor(v, cv2.COLOR_BGR2GRAY) for v in views], np.float32)
    floor = find_bonnet(views, fov)

    street = grey[:, int(height * 0.45):int(height * max(0.6, floor))]
    middle = float(np.median(street))
    light = _ramp(middle, 232, 205) * _ramp(middle, 16, 34) * _ramp((street > 248).mean(), 0.3, 0.06)

    # Degrees from the horizon up to the edge of the view, and down to the car itself.
    side = math.tan(math.radians(fov / 2)) * height / width
    up, down = math.degrees(math.atan(side)), math.degrees(math.atan(side * (2 * floor - 1)))
    space = 0.3 + 0.7 * min(_ramp(up + down, 38, 56), _ramp(down, 6, 19))
    if sphere and len(views) >= 4 and _hangs_in(views, fov):
        space *= 0.25

    # Dirt on the lens hides what is far away, right in the middle of the picture. A clean one has it sharp.
    fine = [np.sqrt(np.maximum(0, cv2.blur((g - cv2.GaussianBlur(g, (0, 0), 2)) ** 2, (24, 24)))) for g in grey]
    fine = np.median(fine, axis=0)[int(height * 0.4):int(height * 0.75)]
    middle, left, right = (fine[:, width // 2 + x - 8:width // 2 + x + 8].mean(axis=1).max() for x in (0, -48, 48))
    space *= 0.3 + 0.7 * _ramp(middle / max(left, right, 1e-6), 0.3, 0.55)

    # Houses, trees and signs, rather than sky and asphalt.
    beside = grey[:, int(height * 0.08):int(height * 0.56)]
    busy = [cv2.GaussianBlur((g - cv2.GaussianBlur(g, (0, 0), 3)) ** 2, (0, 0), 4) > 36 for g in beside]
    sights = 0.4 + 0.6 * _ramp(np.mean(busy), 0.2, 0.65)
    # Tunnels and streets under thick trees are gloomy. Any sky, clear or cloudy, is bright in blue.
    sky = float(np.median([(v[:int(height * 0.42), :, 0] > 135).mean() for v in views]))
    return light * space * sights * (0.6 + 0.4 * _ramp(sky, 0.1, 0.3)), floor


def _hangs_in(views, fov):
    """Whether the car's own equipment is in the sky of every picture. Survey cars carry a lot of it."""
    height, width = views[0].shape[:2]
    lines = steady_lines([v[::-1] for v in views], fov)
    if not lines or max(score for score, _ in lines) < 0.9 * SIGHT:
        return False
    top = [v[:int(height * 0.36), width // 4:-width // 4] for v in views]
    kept, all_ = structure(top)
    return kept.sum() > 0.11 * all_.sum() and (kept > 5).mean() > 0.08


def stands_out(view, fov, elevation):
    """
    How clearly a tall landmark can be seen in a picture that looks towards it, from 0 to 1.

    Between the roofs and its top there has to be something dark with sky on both sides.

    :param elevation: how many degrees above the horizon its top is
    """
    view = cv2.resize(view, (320, round(320 * view.shape[0] / view.shape[1])), interpolation=cv2.INTER_AREA)
    height, width = view.shape[:2]
    focal = width / 2 / math.tan(math.radians(fov / 2))
    top = min(elevation, math.degrees(math.atan(height / 2 / focal)) - 1)
    high, low = (round(height / 2 - focal * math.tan(math.radians(part * top))) for part in (0.9, 0.4))
    # The sky is bright in blue, with or without clouds.
    band = cv2.blur(view[..., 0], (3, 3)).astype(np.float32)[max(0, high):max(low, high + 1)]
    beside, reach = (round(focal * math.tan(math.radians(angle))) for angle in (9, 16))
    columns = np.arange(max(beside, width // 2 - reach), min(width - beside, width // 2 + reach))
    left, right = (band[:, columns + side] - band[:, columns] for side in (-beside, beside))
    seen = (np.minimum(left, right) > 22) & (np.abs(left - right) < 0.6 * np.minimum(left, right))
    return float(cv2.dilate(seen.astype(np.uint8), np.ones((1, 3))).mean(axis=0).max())
