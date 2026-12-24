"""
Choosing which pictures to drive through.

A video does not need the whole road. It needs a handful of scenes, from the outskirts to the
landmark, and each of them has to be good: many pictures close together, taken by the same
car on the same day, sharp, and looking down the road.
"""
import math

import numpy as np

from quiz.geo import angle_diff, bearing, distance_m, smooth_headings

SCENES = 6
FEWEST_SCENES = 4
STAGES = (7000, 3800, 2000, 1000, 400, 0)  # metres from the destination at which the scenes should end
LONGEST, SHORTEST = 110.0, 28.0  # metres of road in a scene
WIDEST_GAP, SMALLEST_GAP = 16.0, 2.6  # metres between neighbouring pictures


def _thin(pictures, places):
    """Leave out pictures that are so close to the one before that they add nothing."""
    kept = [0] if len(places) else []
    for i in range(1, len(places)):
        if places[i] - places[kept[-1]] >= SMALLEST_GAP:
            kept.append(i)
    return [pictures[i] for i in kept], [places[i] for i in kept]


def runs(pictures):
    """Groups of (picture, metres along the road) that one car took without a large gap, in driving order."""
    cars = {}
    for picture, along in pictures:
        cars.setdefault((picture.source, picture.sequence), []).append((along, picture))
    for car in cars.values():
        car.sort(key=lambda item: item[0])
        places, group = [a for a, _ in car], [p for _, p in car]
        group, places = _thin(group, places)
        start = 0
        for i in range(1, len(group) + 1):
            if i == len(group) or places[i] - places[i - 1] > WIDEST_GAP:
                if i - start >= 4 and places[i - 1] - places[start] >= SHORTEST:
                    yield group[start:i], places[start:i]
                start = i


def directions(group, otherwise):
    """
    Where the car goes at each of these pictures, as compass directions.

    The line on the map turns at a corner at once, and is not always in the same place as the road.
    """
    result = []
    for i, picture in enumerate(group):
        behind = [p.point for p in group[:i + 1] if distance_m(p.point, picture.point) < 14]
        ahead = [p.point for p in group[i:] if distance_m(p.point, picture.point) < 14]
        here, there = np.mean(behind, axis=0), np.mean(ahead, axis=0)
        result.append(bearing(here, there) if distance_m(here, there) > 3 else otherwise[i])
    return smooth_headings(result)


def _turn(scene):
    """How much of a corner there is in a scene, from 0 to 1. Upright videos show little of what is around a corner."""
    part = max(1, len(scene) // 5)
    before, after = (bearing(a.point, b.point) for a, b in ((scene[0], scene[part]), (scene[-1 - part], scene[-1])))
    return min(1.0, max(0.0, abs(angle_diff(before, after)) - 15) / 30)


def _windows(pictures, off, taste):
    """Possible scenes: (value, start, end, pictures). The value says how good it would look."""
    for group, places in runs(pictures):
        places = np.array(places)
        begin = places[0]
        while True:
            chosen = np.flatnonzero((places >= begin) & (places <= begin + LONGEST))
            if len(chosen) < 4 or places[chosen[-1]] - places[chosen[0]] < SHORTEST:
                break
            scene = [group[i] for i in chosen]
            start, end = float(places[chosen[0]]), float(places[chosen[-1]])
            gap = (end - start) / (len(chosen) - 1)
            crooked = np.mean([off[p.id] for p in scene]) + _turn(scene)
            value = 1.0 + min(1.0, (end - start) / 80) - 0.07 * max(0.0, gap - 4) + np.mean([p.worth for p in scene]) - crooked
            mark = taste(scene)
            if mark is not None:
                yield value + 2.5 * mark, start, end, scene
            if chosen[-1] == len(places) - 1:
                break
            begin = begin + 25


def choose(pictures, off, length, taste=lambda scene: 0.0, count=SCENES):
    """
    The best scenes along a road, in driving order, as lists of pictures. None if there are not enough.

    :param pictures: (picture, metres along the road) for everything that looks down this road
    :param off: per picture id, 0 to 1, how far it is from where and how it should be
    :param length: metres of the whole road
    :param taste: how nice a list of pictures looks from 0 to 1, or None if it cannot be used
    """
    windows = sorted(_windows(pictures, off, taste), key=lambda w: w[2])
    if not windows:
        return None
    starts, ends = (np.array([w[i] for w in windows]) for i in (1, 2))
    shrink = min(1.0, max(0.0, length - 300) / STAGES[0])
    for scenes in range(count, FEWEST_SCENES - 1, -1):
        wanted = np.interp(np.linspace(0, 1, scenes), np.linspace(0, 1, len(STAGES)), STAGES) * shrink
        best, back = None, []
        for stage in wanted:
            away = np.abs((length - ends) - stage)
            value = np.array([w[0] for w in windows]) + 0.8 * np.exp(-away / (300 + 0.5 * stage))
            if best is not None:
                # The best way to get here, among scenes that end before this one starts.
                order = np.maximum.accumulate(best)
                leader = np.array([int(np.argmax(best[:i + 1])) for i in range(len(best))])
                before = np.searchsorted(ends, starts - 15, side="right") - 1
                value = np.where(before >= 0, value + order[np.maximum(before, 0)], -np.inf)
                back.append(np.where(before >= 0, leader[np.maximum(before, 0)], -1))
            best = value
        if np.isfinite(best.max()):
            index = int(np.argmax(best))
            chosen = [index]
            for step in reversed(back):
                chosen.append(int(step[chosen[-1]]))
            return [windows[i][3] for i in reversed(chosen)]
    return None


def farthest(height):
    """From how many metres away a landmark of this height is still worth looking at."""
    return max(190.0, min(1.6 * height, 480.0))


def landmark_view(pictures, target, height=0.0):
    """
    A short scene that looks at the landmark, or None: [(picture, heading)].

    A 360 degree picture can be turned towards it. Any other one has to look at it already.

    :param height: of the landmark in metres, if it is tall
    """
    # Close enough to recognise it, and far enough to see all of it.
    best_place = max(65.0, min(height, 330.0))
    seen = []
    for picture in pictures:
        away = distance_m(picture.point, target)
        if not 18 < away < farthest(height) or (picture.sphere and away > 0.7 * farthest(height)):
            continue
        direction = bearing(picture.point, target)
        if not picture.sphere and abs(angle_diff(picture.compass, direction)) > min(24, picture.fov * 0.32):
            continue
        seen.append((picture, direction, picture.worth + 0.6 - abs(math.log(away / best_place)) * 0.6))
    cars = {}
    for item in seen:
        cars.setdefault((item[0].source, item[0].sequence), []).append(item)
    best, best_value = None, -math.inf
    for car in cars.values():
        car.sort(key=lambda item: item[0].captured)
        group = []
        for item in [*car, None]:
            step = distance_m(group[-1][0].point, item[0].point) if group and item else math.inf
            if item and group and step < SMALLEST_GAP:
                continue
            if group and step > WIDEST_GAP * 0.8:
                for start in range(0, len(group), 4):
                    part = group[start:start + 9]
                    value = np.mean([v for _, _, v in part]) + min(len(part), 6) * 0.12
                    if value > best_value:
                        best, best_value = part, value
                group = []
            if item:
                group.append(item)
    if best is None:
        return None
    # Come closer rather than drive away, also if the car went the other way.
    if distance_m(best[0][0].point, target) < distance_m(best[-1][0].point, target):
        best = best[::-1]
    headings = smooth_headings([d for _, d, _ in best])
    return [(p, h if p.sphere else p.compass) for (p, _, _), h in zip(best, headings)]
