"""
Turning street pictures into a drive.

Street pictures are taken every few metres. Shown one after another they look like a slide
show, and dissolving between them looks like a dream sequence. This module works out what a
camera between two pictures would have seen instead:

1. *Where was each camera?* Details that appear in two neighbouring pictures tell how the
   camera moved and turned in between. The shaking is smoothed out of that path.
2. *A rough model of a street* (a road, a wall on either side, far away sky) says how
   things move past: the road under the car fast, the end of the street hardly at all.
3. *What the model gets wrong* is measured by comparing the two pictures after both have been
   moved to the same spot, and corrected bit by bit along the way.

Pictures come in scenes. Within a scene the camera moves without a cut.
"""
import math
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from quiz.audio import MediaError
from quiz.geo import angle_diff

# Metres from the camera down to the road and to the houses on the left and right, and how much the road rises or
# falls in relation to the camera, which is often mounted at a slight angle.
STREET = 2.0, 10.0, 10.0, 0.0
SKY, FAR = 40.0, 120.0  # metres up to where nothing is near any more, and to the end of the street
SMALL = 480  # the longest side of the pictures that are compared with each other
CELL = 8  # the movement is worked out for every eighth pixel, and is smooth in between


def smoothstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def rotation(yaw, pitch=0.0, roll=0.0):
    """Camera to world, in degrees. The camera looks along z, with x to the right and y down."""
    a, b, c = (math.radians(v) for v in (yaw, pitch, roll))
    turn = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    nod = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    tilt = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return turn @ nod @ tilt


def angles(matrix):
    """The yaw, pitch and roll of a rotation, in degrees."""
    yaw = math.atan2(matrix[0, 2], matrix[2, 2])
    pitch = math.asin(max(-1.0, min(1.0, -matrix[1, 2])))
    roll = math.atan2(matrix[1, 0], matrix[1, 1])
    return tuple(math.degrees(v) for v in (yaw, pitch, roll))


def details(image):
    """Recognisable spots in a picture, in pixels, with their descriptions."""
    scale = min(1.0, 960 / max(image.shape[:2]))
    grey = cv2.cvtColor(cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    road = np.zeros_like(grey)
    road[int(len(grey) * 0.55):] = 255
    # A road is so much plainer than what is beside it that it would get no spots at all without a search of its own.
    spots, words = [], []
    for finder, where in ((cv2.SIFT_create(2000, contrastThreshold=0.02), None),
                          (cv2.SIFT_create(1200, contrastThreshold=0.004), road)):
        found, described = finder.detectAndCompute(grey, where)
        if described is not None:
            spots += [s.pt for s in found]
            words.append(described)
    if len(spots) < 12:
        return np.zeros((0, 2)), np.zeros((0, 128), np.float32)
    words = np.concatenate(words)
    return np.array(spots) / scale, np.sqrt(words / (words.sum(axis=1, keepdims=True) + 1e-7))


@dataclass
class Movement:
    """How the camera moved between two pictures."""
    turn: np.ndarray  # rotation from the second camera to the first
    direction: np.ndarray  # where the camera went, seen from the first
    points: np.ndarray  # things that both pictures show, seen from the first; one unit is the length of the step


def movement(first, second, fov_first, fov_second, size_first, size_second):
    """
    Work out the movement between two pictures, or None if they have too little in common.

    :param first: what `details` found in the earlier picture
    """
    if len(first[0]) < 30 or len(second[0]) < 30:
        return None
    pairs = cv2.BFMatcher().knnMatch(first[1], second[1], k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.78 * p[1].distance]
    if len(good) < 30:
        return None

    def rays(points, fov, size):
        focal = size[0] / 2 / math.tan(math.radians(fov / 2))
        return (points - np.array(size) / 2) / focal

    a = rays(first[0][[m.queryIdx for m in good]], fov_first, size_first)
    b = rays(second[0][[m.trainIdx for m in good]], fov_second, size_second)
    try:
        essential, inliers = cv2.findEssentialMat(a, b, np.eye(3), cv2.RANSAC, 0.999, 0.0016)
        if essential is None or essential.shape != (3, 3):
            return None
        count, turn, shift, mask = cv2.recoverPose(essential, a, b, np.eye(3), mask=inliers)
    except cv2.error:
        return None  # there is no answer when all points are on one line, or did not move at all
    if count < 24 or count < 0.2 * len(good):
        return None
    good = mask.ravel() > 0
    cameras = np.eye(3, 4), np.hstack([turn, shift])
    points = cv2.triangulatePoints(*cameras, a[good].T, b[good].T)
    points = (points[:3] / points[3]).T
    points = points[(points[:, 2] > 0.2) & (points[:, 2] < 60)]
    return Movement(turn.T, (-turn.T @ shift).ravel(), points)


def find_road(clouds):
    """
    The road in the points seen from each picture: (metres below the camera, slope), or None.

    Few of the points lie on the road. But none lie below it, and the camera has the same height in every picture.
    """
    points = np.concatenate([c for c in clouds] or [np.zeros((0, 3))])
    points = points[(points[:, 1] > 0.4) & (np.abs(points[:, 0]) < 7) & (points[:, 2] < 45)]
    if len(points) < 25:
        return None
    down, ahead = points[:, 1], points[:, 2]
    slack = 0.06 + 0.012 * ahead
    weight = 1 / (1 + ahead / 12)
    best = 0.0, None
    for slope in np.linspace(-0.09, 0.09, 37):
        level = down + slope * ahead
        for height in np.arange(0.9, 3.8, 0.05):
            off = level - height
            score = (weight * np.clip(1.4 - np.abs(off) / slack, 0, 1)).sum() - 0.7 * (weight * (off > slack)).sum()
            if score > best[0]:
                best = score, (float(height), float(slope))
    return best[1] if best[0] > 8 else None


def thumbnail(image):
    scale = 320 / max(image.shape[:2])
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


SIGHT = 5.0  # how strong an edge has to be to count as part of the car


def structure(pictures):
    """Per pixel: how strong the edges are that stay in the same place in all pictures, and how strong edges are at all."""
    kept = every = 0
    soft = [cv2.GaussianBlur(p, (0, 0), 1.2) for p in pictures]
    for across, down in ((0, 1), (1, 0)):
        edges = np.array([cv2.Sobel(p, cv2.CV_32F, across, down, scale=0.25) for p in soft])
        low, high = np.percentile(edges, [20, 80], axis=0)
        kept = kept + (np.minimum(np.abs(low), np.abs(high)) * (np.sign(low) == np.sign(high))).max(axis=-1)
        every = every + np.abs(edges).mean(axis=0).max(axis=-1)
    return kept, every


def steady_lines(pictures, fov, count=5):
    """
    Lines across the middle of the lower half that are in the same place in every picture: [(strength, top row)].

    Nothing on the road stays where it is while the car drives, except what is far away. So the search
    begins well below the horizon, which is in the middle.
    """
    height, width = pictures[0].shape[:2]
    soft = np.array([cv2.GaussianBlur(p, (0, 0), 1.2) for p in pictures])
    start = int(height / 2 + math.tan(math.radians(12)) / math.tan(math.radians(fov / 2)) * width / 2)
    edges = np.array([cv2.Sobel(p, cv2.CV_32F, 0, 1, scale=0.25) for p in soft])[:, start:, int(width * 0.28):int(width * 0.72)]
    if edges.shape[1] < 8:
        return []
    # An edge of the car is there in nearly every picture, and always from light to dark or from dark to light.
    low, high = np.percentile(edges, [15, 85], axis=0)
    strength = np.minimum((np.minimum(np.abs(low), np.abs(high)) * (np.sign(low) == np.sign(high))).max(axis=-1), 14)
    strength[:-1][np.cumprod(np.diff(strength, axis=0) <= 0, axis=0) > 0] = 0  # the lower end of something above the start
    lines = []
    for _ in range(count):
        # The strongest way from the left to the right that goes up or down by at most one pixel at a time.
        best, back = strength[:, 0].copy(), []
        for column in strength.T[1:]:
            ways = np.stack([np.r_[-np.inf, best[:-1]] - 1, best, np.r_[best[1:], -np.inf] - 1])
            back.append(ways.argmax(axis=0))
            best = ways.max(axis=0) + column
        rows = [int(best.argmax())]
        for step in reversed(back):
            rows.append(rows[-1] + int(step[rows[-1]]) - 1)
        rows = rows[::-1]
        lines.append((float(best.max()) / len(rows), start + float(np.percentile(rows, 10))))
        for column, row in enumerate(rows):
            strength[max(0, row - 4):row + 5, column] = 0
    return lines


def find_bonnet(pictures, fov):
    """
    How much of the pictures' height shows the street, before the car's own bonnet or roof begins.

    :param pictures: small pictures of one scene
    :param fov: how many degrees they show from left to right
    """
    if len(pictures) < 4 or len({p.shape for p in pictures}) > 1:
        return 1.0
    lines = steady_lines(pictures, fov)
    strongest, row = max(lines, default=(0.0, 0.0))
    if strongest < SIGHT:
        return 1.0
    height = len(pictures[0])
    # The car has several edges, such as a roof rack and the end of the roof. The highest one counts.
    row = min(r for score, r in lines if score > 0.6 * strongest or (score > 0.4 * strongest and 0 < row - r < 0.08 * height))
    return max(0.55, (row - 2) / height)


@dataclass(eq=False)
class Scene:
    """A stretch of road that is driven without a cut."""
    shots: list
    start: float  # seconds
    end: float
    turns: np.ndarray = field(default=None, repr=False)  # camera to world, per picture
    places: np.ndarray = field(default=None, repr=False)  # metres, per picture
    calm: np.ndarray = field(default=None, repr=False)  # yaw, pitch and roll of the smoothed camera, per picture
    aim: np.ndarray = field(default=None, repr=False)  # degrees to the right at which there is something to see, per picture
    look: np.ndarray = field(default=None, repr=False)  # like `calm`, but turned towards that
    marks: np.ndarray = field(default=None, repr=False)  # share of the way at which each picture is reached
    sizes: list = field(default_factory=list, repr=False)
    streets: list = field(default_factory=list, repr=False)  # see STREET, per pair of pictures
    clouds: dict = field(default_factory=dict, repr=False)  # things seen in both pictures of a pair, seen from the first
    floor: float = 1.0  # share of the height above which the pictures show the street, not the car itself
    rise: float = 0.0  # how far the camera looks up


class Drive:
    """The camera's path through all scenes, which can be asked for the view at any moment."""

    overscan = 1.07  # how much of each picture is kept back for steadying the camera
    vivid = 1.22 * np.eye(3) - 0.22 * np.array([[0.114, 0.587, 0.299]] * 3)
    lens = {True: 82.0, False: 62.0}  # the widest vertical angle of view, for an upright and a lying picture

    def __init__(self, shots, folder, scenes, creep=2.5):
        """
        :param shots: all pictures in order; a new scene starts wherever `shot.scene` changes
        :param scenes: (start, end) in seconds for each scene
        :param creep: metres to roll on through a scene that has a single picture
        """
        self.folder, self.creep = str(folder), creep
        groups = OrderedDict()
        for shot in shots:
            groups.setdefault(shot.scene, []).append(shot)
        if not groups or len(groups) != len(scenes):
            raise ValueError(f"{len(groups)} scenes with pictures, but times for {len(scenes)}")
        self.duration = scenes[-1][1]
        self._pictures, self._pairs, self._levels, self._curves = OrderedDict(), OrderedDict(), {}, {}
        self._lock = threading.Lock()
        with ThreadPoolExecutor(os.cpu_count() or 2) as pool:
            self.scenes = [self._survey(Scene(group, *times), pool) for group, times in zip(groups.values(), scenes)]

    # Working out the path

    @staticmethod
    def _grade(pixels):
        """A brightness curve that uses the whole range from black to white, without overdoing it."""
        grey = pixels @ (0.114, 0.587, 0.299)
        low, high = min(48.0, np.percentile(grey, 0.5)), max(190.0, np.percentile(grey, 99.0))
        scaled = np.clip((np.arange(256) - low * 0.9) / (high - low * 0.9), 0, 1)
        middle = np.clip((np.median(grey) - low * 0.9) / (high - low * 0.9), 0.05, 0.95)
        gamma = np.clip(math.log(0.5) / math.log(middle), 0.7, 1.15)
        curve = scaled ** gamma
        return 255 * (0.75 * curve + 0.25 * curve ** 2 * (3 - 2 * curve))

    def _read(self, shot):
        image = cv2.imread(os.path.join(self.folder, shot.file))
        if image is None:
            raise MediaError(f"Picture {shot.file} is missing or damaged")
        return image

    @staticmethod
    def _road_light(pictures, floor):
        """
        How much brighter to make each row of the pictures, so that the road is as bright below as further up.

        Lenses darken the edges, and asphalt looks darker close by. Left alone, that shows as a line across
        the road where one picture ends and the previous one goes on.
        """
        pictures = [p for p in pictures if p.shape == pictures[0].shape]
        middle = slice(pictures[0].shape[1] // 6, -pictures[0].shape[1] // 6)
        rows = np.median([np.median(p[:, middle].mean(axis=-1), axis=1) for p in pictures], axis=0) + 8
        height, slope = len(rows), np.ones(len(rows))
        start, end = int(height * 0.66), max(int(height * 0.7), int(height * floor))
        rows = np.convolve(np.pad(rows, 6, mode="edge"), np.ones(13) / 13, mode="valid")
        slope[start:end] = np.clip(rows[start] / rows[start:end], 0.75, 1.35)
        slope[end:] = slope[end - 1]
        return slope

    def _survey(self, scene, pool):
        def look(shot):
            image = self._read(shot)
            small = thumbnail(image)
            return image.shape[1::-1], details(image), small.reshape(-1, 3).mean(axis=0), small

        shots = scene.shots
        looks = list(pool.map(look, shots))
        scene.sizes = [look[0] for look in looks]
        scene.floor = shots[0].floor or find_bonnet([look[3] for look in looks], shots[0].fov)
        # Even out the exposure within a scene, so that it does not flicker.
        for i, shot in enumerate(shots):
            around = np.mean([look[2] for look in looks[max(0, i - 3):i + 4]], axis=0)
            ratio = around / np.maximum(looks[i][2], 1.0)
            # Mostly brightness: a red bus in one picture must not make its road green.
            level = around.mean() / max(looks[i][2].mean(), 1.0)
            self._levels[shot.file] = np.clip(level ** 0.8 * (ratio / level) ** 0.2, 0.75, 1.3)
        curve = self._grade(np.concatenate([look[3].reshape(-1, 3) for look in looks]))
        slope = self._road_light([look[3] for look in looks], scene.floor)
        self._curves.update((shot.file, (curve, slope)) for shot in shots)

        def compare(i):
            if abs(shots[i + 1].along - shots[i].along) < 0.5:
                return None  # turning on the spot, which is known exactly
            return movement(looks[i][1], looks[i + 1][1], shots[i].fov, shots[i + 1].fov, *scene.sizes[i:i + 2])

        moves = list(pool.map(compare, range(len(shots) - 1)))
        turns, places, steps, clouds = [np.eye(3)], [np.zeros(3)], [], {}
        for i, move in enumerate(moves):
            step = max(0.0, shots[i + 1].along - shots[i].along)
            turn = angle_diff(shots[i].heading, shots[i + 1].heading)
            relative, direction = rotation(turn), rotation(shots[i].drift + turn / 2)[:, 2]
            if move is not None:
                seen, went = move.turn, move.direction
                yaw, pitch, roll = angles(seen)
                # Trust what the pictures say, unless it is not something that a car can do.
                if abs(angle_diff(yaw, turn)) < 25 and abs(pitch) < 12 and abs(roll) < 12 and went @ direction > 0.7:
                    relative, direction = seen, went
                    clouds[i] = move.points * step
            turns.append(turns[-1] @ relative)
            places.append(places[-1] + turns[-2] @ direction * step)
            steps.append(step)
        scene.turns, scene.places = np.array(turns), np.array(places)
        steps = np.array(steps)
        road = find_road([cloud for cloud in clouds.values()])
        height, slope = road or (STREET[0], STREET[3])
        scene.streets = [(height, *STREET[1:3], slope)] * len(steps)
        for i, cloud in clouds.items():
            level = cloud[:, 1] + slope * cloud[:, 2]
            street = [height, *STREET[1:3], slope]
            on_road = level[(np.abs(cloud[:, 0]) < 7) & (np.abs(level / height - 1) < 0.25) & (cloud[:, 2] < 45)]
            if road and len(on_road) >= 8:
                # The camera does not change height. Where the road seems nearer, the car went further than the map says.
                street[0] = float(np.median(on_road))
                steps[i] *= height / street[0]
            for part, side in ((1, -1), (2, 1)):
                beside = side * cloud[(level < 0.7 * height) & (cloud[:, 2] < 60), 0]
                beside = beside[beside > 2]
                if len(beside) >= 10:
                    street[part] = float(np.clip(np.percentile(beside, 40), 3, 40))
            scene.streets[i] = tuple(street)

        scene.clouds = clouds
        raw = np.array([angles(t) for t in turns])
        raw = np.degrees(np.unwrap(np.radians(raw), axis=0))
        scene.calm = self._smooth(raw, 2.2)
        scene.look = scene.calm
        scene.aim = self._smooth(np.array([[shot.aim] for shot in shots], float), 2.2)[:, 0]
        # Positions are only roughly known. Averaging neighbouring steps keeps the speed even.
        steps = self._smooth(steps[:, None], 1.0)[:, 0] if len(steps) else np.zeros(0)
        swing = np.abs(np.diff(raw[:, 0])) / 6  # turning on the spot counts as if six degrees were a metre
        effort = np.maximum(np.where(steps < 0.5, swing, steps), 0.2) if len(steps) else steps
        scene.marks = np.concatenate([[0.0], np.cumsum(effort)]) / max(1e-6, effort.sum())
        return scene

    @staticmethod
    def _smooth(rows, sigma):
        if len(rows) < 3:
            return rows
        reach = max(1, int(round(sigma * 3)))
        kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
        kernel /= kernel.sum()
        # Mirrored around the end points, so that the ends stay where they are.
        before = 2 * rows[0] - rows[np.minimum(np.arange(reach, 0, -1), len(rows) - 1)]
        after = 2 * rows[-1] - rows[np.maximum(len(rows) - 2 - np.arange(reach), 0)]
        padded = np.concatenate([before, rows, after])
        return np.stack([np.convolve(c, kernel, mode="valid") for c in padded.T], axis=1)

    # Drawing

    def _picture(self, shot):
        with self._lock:
            if shot.file in self._pictures:
                self._pictures.move_to_end(shot.file)
                return self._pictures[shot.file]
        image = self._read(shot)
        levels = np.clip(np.arange(256)[:, None] * self._levels[shot.file], 0, 255)
        curve, slope = self._curves[shot.file]
        image = cv2.LUT(image, (np.interp(levels, np.arange(256), curve) + 0.5).astype(np.uint8)[:, None, :])
        # A little more colour, because phones are watched in daylight.
        image = cv2.transform(image, self.vivid)
        rows = np.interp(np.linspace(0, 1, len(image)), np.linspace(0, 1, len(slope)), slope)
        for start in range(0, len(image), 64):
            strip = image[start:start + 64]
            strip[:] = np.clip(strip * rows[start:start + 64, None, None].astype(np.float32) + 0.5, 0, 255)
        with self._lock:
            self._pictures[shot.file] = image
            while len(self._pictures) > 12:
                self._pictures.popitem(last=False)
        return image

    def _half_height(self, scene, size):
        """
        Half the height of the view, one metre ahead: as wide as the pictures allow.

        It also decides how far to look up (`scene.rise`), so that the bonnet stays out of sight.
        """
        wide, high = size
        half, rise = math.tan(math.radians(self.lens[high > wide] / 2)), []
        for shot, (width, height) in zip(scene.shots, scene.sizes):
            side = math.tan(math.radians(shot.fov / 2))
            up, down = side * height / width, side * height / width * (2 * scene.floor - 1)
            half = min(half, (up + down) / 2 / self.overscan, side / self.overscan * high / wide)
            rise.append((up, down))
        # Look up a little: the sky and the houses say more about a place than the road does.
        up, down = min(u for u, _ in rise), min(d for _, d in rise)
        scene.rise = min(up - half * self.overscan, max(half * self.overscan - down, half * 0.12))
        # Turn towards what there is to see, as far as the pictures reach.
        room = min(shot.fov / 2 for shot in scene.shots) - math.degrees(math.atan(half * self.overscan * wide / high))
        turned = np.clip(scene.aim, -max(0.0, room), max(0.0, room))
        scene.look = scene.calm + np.stack([turned, 0 * turned, 0 * turned], axis=1)
        return half

    @staticmethod
    def _grid(size):
        """Pixel coordinates for every eighth pixel, up to and including the edges."""
        columns, rows = math.ceil(size[0] / CELL) + 1, math.ceil(size[1] / CELL) + 1
        return np.meshgrid(np.arange(columns, dtype=np.float32) * CELL, np.arange(rows, dtype=np.float32) * CELL)

    @staticmethod
    def _reach(x, y, z, street):
        """Distance along a ray (seen from the car) until it hits the model of the street."""
        road, left, right, tilt = np.asarray(street, np.float32)
        side = np.where(x < 0, -x / left, x / right)
        near = (np.maximum(y + z * tilt, 0) / road) ** 6 + side ** 6 + (np.maximum(-y, 0) / SKY) ** 6 + (np.abs(z) / FAR) ** 6
        return np.maximum(near, 1e-18) ** (-1 / 6)

    def _project(self, scene, index, place, turn, half, size, x, y, street):
        """Where in picture `index` to find the things seen at pixels x, y of the camera's view."""
        scale = 2 * half / size[1]
        rays = np.stack([(x - size[0] / 2) * scale, (y - size[1] / 2) * scale - scene.rise, np.ones_like(x)],
                        axis=-1).astype(np.float32)
        rays = rays @ turn.T.astype(np.float32)
        reach = self._reach(rays[..., 0], rays[..., 1], rays[..., 2], street)
        points = rays * reach[..., None] + (place - scene.places[index]).astype(np.float32)
        points = points @ scene.turns[index].astype(np.float32)
        width, height = scene.sizes[index]
        focal = width / 2 / math.tan(math.radians(scene.shots[index].fov / 2))
        depth = np.maximum(points[..., 2], 0.05)
        return ((points[..., 0] / depth * focal + width / 2 - 0.5).astype(np.float32),
                (points[..., 1] / depth * focal + height / 2 - 0.5).astype(np.float32))

    @staticmethod
    def _inside(u, v, size, floor=1.0, margin=0.05):
        """1 within a picture, falling to 0 at its edge."""
        margin = size[0] * margin
        edge = np.minimum(np.minimum(u, size[0] - 1 - u), np.minimum(v, size[1] * floor - 1 - v))
        return np.clip(edge / margin, 0, 1)

    @staticmethod
    def _full(field_, size):
        """Fill in the pixels between the grid points."""
        rows, columns = field_.shape[:2]
        to_grid = np.array([[1 / CELL, 0, 0], [0, 1 / CELL, 0]], np.float64)
        return cv2.warpAffine(field_, to_grid, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE) if rows and columns else field_

    def _pose(self, scene, i, part):
        place = scene.places[i] + (scene.places[i + 1] - scene.places[i]) * part
        # A curve through the smoothed angles, so that turns start and stop softly.
        calm = scene.look
        before = (calm[i + 1] - calm[i - 1]) / 2 if i else calm[i + 1] - calm[i]
        after = (calm[i + 2] - calm[i]) / 2 if i + 2 < len(calm) else calm[i + 1] - calm[i]
        t, t2, t3 = part, part ** 2, part ** 3
        look = (2 * t3 - 3 * t2 + 1) * calm[i] + (t3 - 2 * t2 + t) * before + (3 * t2 - 2 * t3) * calm[i + 1] \
            + (t3 - t2) * after
        return place, rotation(*look)

    def _shrunk(self, scene, index, step):
        """A small grey copy of a picture with even contrast, for comparing it with its neighbour."""
        picture = self._picture(scene.shots[index])
        grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
        grey = cv2.resize(grey, None, fx=1 / step, fy=1 / step, interpolation=cv2.INTER_AREA)
        return cv2.createCLAHE(3.0, (6, 6)).apply(grey)

    def _pair(self, scene, i, size, half):
        """
        What the street model gets wrong between pictures i and i + 1, measured from halfway.

        :return: how far to look beside the place that the model gives in the first and in the second picture,
                 for a camera that is all the way at the other one, and how sure this is
        """
        key = scene.shots[i].file, scene.shots[i + 1].file, scene.start, size
        with self._lock:
            if key in self._pairs:
                return self._pairs[key]
        place, turn = self._pose(scene, i, 0.5)
        shrink = SMALL / max(size)
        small = round(size[0] * shrink), round(size[1] * shrink)
        x, y = np.meshgrid(np.arange(small[0], dtype=np.float32), np.arange(small[1], dtype=np.float32))
        steps = [max(1.0, 2 * half / small[1] * scene.sizes[n][0] / 2 / math.tan(math.radians(scene.shots[n].fov / 2)))
                 for n in (i, i + 1)]
        sources = [self._shrunk(scene, n, step) for n, step in zip((i, i + 1), steps)]

        known = self._known(scene, i, place, turn, half, small)
        pictures, inside = [], np.ones((small[1], small[0]), np.float32)
        for n, source, step, offset in zip((i, i + 1), sources, steps, known):
            u, v = self._project(scene, n, place, turn, half, small, x + offset[..., 0], y + offset[..., 1], scene.streets[i])
            pictures.append(cv2.remap(source, np.float32((u + 0.5) / step - 0.5), np.float32((v + 0.5) / step - 0.5),
                                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
            inside *= self._inside(u, v, scene.sizes[n], scene.floor).astype(np.float32)
        finder = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        finder.setFinestScale(1)
        there, back = finder.calc(*pictures, None), finder.calc(pictures[1], pictures[0], None)
        home = cv2.remap(back, x + there[..., 0], y + there[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        flow = (there - back) / 2
        amount = np.hypot(flow[..., 0], flow[..., 1])
        # Distrust movement that does not lead back to where it came from, and movement that is too large to be a remainder.
        miss = np.hypot(*np.moveaxis(there + home, -1, 0))
        trust = np.exp(-(miss / 2) ** 2 - (amount / 14) ** 4) * inside
        weight = trust + 1e-3
        flow = cv2.GaussianBlur(flow * weight[..., None], (0, 0), 2.5) / cv2.GaussianBlur(weight, (0, 0), 2.5)[..., None]
        flow *= cv2.GaussianBlur(trust, (0, 0), 2.5)[..., None]
        found = (2 * known[0] - flow) / shrink, (2 * known[1] + flow) / shrink, cv2.GaussianBlur(trust, (0, 0), 2)
        found = [f.astype(np.float32) for f in found]
        with self._lock:
            self._pairs[key] = found
            while len(self._pairs) > 8:
                self._pairs.popitem(last=False)
        return found

    def _from_middle(self, scene, i, place, turn, half, size, x, y):
        """Where things that are seen at pixels x, y were seen halfway between the two pictures."""
        middle, straight = self._pose(scene, i, 0.5)
        scale = 2 * half / size[1]
        rays = np.stack([(x - size[0] / 2) * scale, (y - size[1] / 2) * scale - scene.rise, np.ones_like(x)],
                        axis=-1).astype(np.float32) @ turn.T.astype(np.float32)
        points = rays * self._reach(rays[..., 0], rays[..., 1], rays[..., 2], scene.streets[i])[..., None]
        points = (points + (place - middle).astype(np.float32)) @ straight.astype(np.float32)
        depth = np.maximum(points[..., 2], 0.05)
        return (points[..., 0] / depth / scale + size[0] / 2).astype(np.float32), \
            ((points[..., 1] / depth + scene.rise) / scale + size[1] / 2).astype(np.float32)

    def _known(self, scene, i, place, turn, half, small):
        """What the model gets wrong according to the things that were recognised in both pictures, halfway."""
        rows, columns = small[1], small[0]
        result = [np.zeros((rows, columns, 2), np.float32) for _ in range(2)]
        cloud = scene.clouds.get(i)
        if cloud is None:
            return result
        world = cloud @ scene.turns[i].T + scene.places[i]
        ray = (world - place) @ turn
        scale = small[1] / 2 / half
        ray = ray[ray[:, 2] > 0.3]
        at = ray[:, 0] / ray[:, 2] * scale + small[0] / 2, (ray[:, 1] / ray[:, 2] + scene.rise) * scale + small[1] / 2
        seen = (at[0] > 0) & (at[0] < small[0] - 1) & (at[1] > 0) & (at[1] < small[1] - 1)
        at = [c[seen] for c in at]
        if len(at[0]) < 8:
            return result
        world = ray[seen] @ turn.T + place
        for n, target in zip((i, i + 1), result):
            local = (world - scene.places[n]) @ scene.turns[n]
            focal = scene.sizes[n][0] / 2 / math.tan(math.radians(scene.shots[n].fov / 2))
            depth = np.maximum(local[:, 2], 0.05)
            u, v = local[:, 0] / depth * focal + scene.sizes[n][0] / 2 - 0.5, local[:, 1] / depth * focal + scene.sizes[n][1] / 2 - 0.5
            x, y = at
            for _ in range(5):  # find the pixel for which the model comes out at the right spot
                gu, gv = self._project(scene, n, place, turn, half, small, x, y, scene.streets[i])
                x, y = x + (u - gu) * scale / focal * 0.8, y + (v - gv) * scale / focal * 0.8
            dx, dy = x - at[0], y - at[1]
            fine = np.hypot(dx, dy) < 0.16 * max(small)
            corner = np.round(at[0][fine]).astype(int), np.round(at[1][fine]).astype(int)
            marks = np.zeros((rows, columns, 3), np.float32)
            np.add.at(marks, (corner[1], corner[0]), np.stack([dx[fine], dy[fine], np.ones(fine.sum())], axis=1))
            # Things that were recognised vouch for what is around them, the more so the closer it is.
            total = np.zeros_like(marks)
            for reach, weight in ((5, 1.0), (14, 0.15), (40, 0.02)):
                total += weight * reach ** 2 * cv2.GaussianBlur(marks, (0, 0), reach)
            target[:] = total[..., :2] / (total[..., 2:] + 0.004)
        return result

    def _still(self, scene, seconds, size, half):
        """A scene with one picture: roll on a little, so that it does not freeze."""
        share = smoothstep((seconds - scene.start) / max(0.1, scene.end - scene.start) * 0.5 + 0.25) * 2 - 0.3125
        place = scene.places[0] + rotation(scene.shots[0].drift)[:, 2] * self.creep * share
        gx, gy = self._grid(size)
        u, v = self._project(scene, 0, place, rotation(*scene.look[0]), half, size, gx, gy, STREET)
        return self._sample(self._picture(scene.shots[0]), u, v, size)

    def _sample(self, picture, u, v, size):
        return cv2.remap(picture, self._full(u, size), self._full(v, size),
                         cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    @staticmethod
    def _change(first, second, shared):
        """
        How much brighter or darker, per colour, the second view is than the first, for every grid point.

        It is measured where both views show the same things, and carried on to where only one of them shows anything.
        """
        rows, columns = shared.shape
        first, second = (cv2.resize(v, (columns, rows), interpolation=cv2.INTER_AREA).astype(np.float32) for v in (first, second))
        marks = np.dstack([np.clip(second - first, -90, 90), np.ones((rows, columns), np.float32)])
        marks *= shared[..., None].astype(np.float32)
        total = np.zeros_like(marks)
        for reach, weight in ((2.5, 1.0), (8, 0.1), (25, 0.01)):
            total += weight * cv2.GaussianBlur(marks, (0, 0), reach)
        return total[..., :3] / (total[..., 3:] + 1e-3)

    def scene_at(self, seconds):
        return next((s for s in self.scenes if seconds < s.end), self.scenes[-1])

    def frame(self, seconds, size, share=None):
        """
        The view at a moment of the drive, as a BGR picture.

        :param share: how much of the scene has been driven, from 0 to 1. By default the car drives
                      at a steady speed, and rolls to a halt at the very end.
        """
        scene = self.scene_at(seconds)
        half = self._half_height(scene, size)
        if len(scene.shots) == 1:
            return self._still(scene, seconds, size, half)
        if share is None:
            share = (seconds - scene.start) / max(0.1, scene.end - scene.start)
            if scene is self.scenes[-1]:
                share = 1 - (1 - min(1.0, max(0.0, share))) ** 1.6
        share = min(1.0, max(0.0, share))
        i = min(len(scene.shots) - 2, int(np.searchsorted(scene.marks, share, side="right")) - 1)
        part = float((share - scene.marks[i]) / max(1e-9, scene.marks[i + 1] - scene.marks[i]))

        place, turn = self._pose(scene, i, part)
        first, second, trust = self._pair(scene, i, size, half)
        gx, gy = self._grid(size)
        # Things move over the screen, so what was measured halfway has to be looked up where they were then.
        at = [c * SMALL / max(size) for c in self._from_middle(scene, i, place, turn, half, size, gx, gy)]
        first, second, trust = (cv2.remap(m, *at, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                                for m in (first, second, trust))
        maps = [self._project(scene, index, place, turn, half, size, gx + offset[..., 0], gy + offset[..., 1], scene.streets[i])
                for index, offset in ((i, part * first), (i + 1, (1 - part) * second))]
        # Where the two pictures agree they are blended evenly. Where they do not (a passing car, a
        # hidden corner), one takes over from the other quickly, because a ghost is worse than a jump.
        steep = 1 + 9 * (1 - trust)
        later = np.clip((part - 0.5) * steep + 0.5, 0, 1)
        # Beyond the edge of one picture only the other one counts. When the camera reaches a picture, all of it does.
        here = [self._inside(*m, scene.sizes[n], scene.floor, 0.002 + 0.2 * away)
                for n, m, away in ((i, maps[0], part), (i + 1, maps[1], 1 - part))]
        weight = later * here[1]
        rest = (1 - weight) * here[0]
        blend = np.where(weight + rest > 1e-3, weight / (weight + rest + 1e-9), later).astype(np.float32)
        if part < 0.002 or part > 0.998:
            n = round(part)
            return self._sample(self._picture(scene.shots[i + n]), *maps[n], size)
        views = [self._sample(self._picture(scene.shots[n]), *m, size) for n, m in zip((i, i + 1), maps)]
        change = self._change(*views, here[0] * here[1] * (0.1 + trust))
        cover = self._full(blend, size)
        # The light changes evenly from one picture to the next, whichever of the two is seen in a place.
        return cv2.add(cv2.blendLinear(views[0], views[1], 1 - cover, cover),
                       self._full((part - blend)[..., None] * change, size), dtype=cv2.CV_8U)
