"""Pictures from the Google Street View Static API."""
import math
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from quiz.geo import angle_diff, bearing, distance_m, smooth_headings
from quiz.imagery.base import ImageryError, Provider, Shot

STREET_VIEW_URL = "https://maps.googleapis.com/maps/api/streetview"
TILE = 640  # the largest picture the API serves

# Two overlapping tiles make one wide picture with twice the detail of a single one.
PAIR_FOV, PAIR_YAW = 55.0, 24.5
WIDE_FOV, WIDE_HALF_HEIGHT = 96.0, 0.47


def join_tiles(left, right):
    """
    Combine two tiles taken from one spot, PAIR_YAW degrees either side of straight ahead.

    Both are projected onto one flat image plane, which is exact because they
    share a viewpoint, and blended across the few degrees where they overlap.
    """
    focal = (TILE / 2) / math.tan(math.radians(PAIR_FOV / 2))
    width = int(round(2 * focal * math.tan(math.radians(WIDE_FOV / 2))))
    height = int(round(2 * focal * WIDE_HALF_HEIGHT))
    x, y = np.meshgrid((np.arange(width) + 0.5 - width / 2) / focal,
                       (np.arange(height) + 0.5 - height / 2) / focal)
    result = np.zeros((height, width, 3), np.float32)
    for image, yaw in ((left, -PAIR_YAW), (right, PAIR_YAW)):
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        depth = np.maximum(c + x * s, 1e-6)
        u = (x * c - s) / depth * focal + TILE / 2 - 0.5
        v = y / depth * focal + TILE / 2 - 0.5
        tile = cv2.remap(image, u.astype(np.float32), v.astype(np.float32), cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REPLICATE)
        seam = math.tan(math.radians(PAIR_FOV / 2 - PAIR_YAW)) * 0.8
        ramp = np.clip((x / seam + 1) / 2, 0, 1)
        weight = ramp if yaw > 0 else 1 - ramp
        result += tile.astype(np.float32) * weight[..., None].astype(np.float32)
    return np.clip(result, 0, 255).astype(np.uint8)


class GoogleStreetView(Provider):
    name = "google"
    credit = "Imagery © Google"
    workers = 12

    max_turn = 20.0  # degrees between two neighbouring pictures
    max_pan = 150.0  # degrees to look around for the landmark on arrival

    def __init__(self, api_key, quality="high"):
        super().__init__()
        self.api_key = api_key
        self.high = quality != "standard"

    def _panorama(self, point, radius=30):
        """The official panorama nearest to a point, or None. Metadata requests are free."""
        response = self.session.get(f"{STREET_VIEW_URL}/metadata", timeout=20, params={
            "location": f"{point[0]:.6f},{point[1]:.6f}", "radius": radius,
            "source": "outdoor", "key": self.api_key})
        response.raise_for_status()
        data = response.json()
        if data["status"] in ("ZERO_RESULTS", "NOT_FOUND"):
            return None
        if data["status"] != "OK":
            raise ImageryError(f"Google Street View: {data['status']} {data.get('error_message', '')}".strip())
        if "google" not in data.get("copyright", "").lower():
            return None  # a visitor's photo sphere: random height, often indoors
        return data

    def scout(self, route, distances, look_at=None):
        with ThreadPoolExecutor(self.workers) as pool:
            panoramas = list(pool.map(lambda d: self._panorama(route.at(d)), distances))

        shots, seen, furthest = [], set(), -math.inf
        for wanted, panorama in zip(distances, panoramas):
            if panorama is None or panorama["pano_id"] in seen:
                continue
            spot = panorama["location"]["lat"], panorama["location"]["lng"]
            along, _ = route.locate(spot, near=wanted)
            if along < furthest + 3:  # would drive backwards
                continue
            seen.add(panorama["pano_id"])
            furthest = along
            shots.append(Shot(*spot, heading=route.heading_at(along), along=along,
                              source=panorama["pano_id"], fov=WIDE_FOV if self.high else 90.0,
                              captured=panorama.get("date", "")))
        for shot, heading in zip(shots, smooth_headings([s.heading for s in shots])):
            shot.heading = heading
        shots = self._soften_turns(shots)
        return self._look_around(shots, look_at) if look_at else shots

    def _soften_turns(self, shots):
        """Add pictures at junctions so that the view swings round instead of jumping."""
        result = shots[:1]
        for shot in shots[1:]:
            previous = result[-1]
            turn = angle_diff(previous.heading, shot.heading)
            extra = min(4, math.ceil(abs(turn) / self.max_turn) - 1)
            result += self._pan(previous, turn, extra)
            result.append(shot)
        return result

    def _look_around(self, shots, target):
        """After the last picture, turn towards the landmark if it is in sight."""
        if not shots or not 15 < distance_m((shots[-1].lat, shots[-1].lng), target) < 500:
            return shots
        last = shots[-1]
        turn = angle_diff(last.heading, bearing((last.lat, last.lng), target))
        turn = max(-self.max_pan, min(self.max_pan, turn))
        steps = math.ceil(abs(turn) / 15)
        return shots + self._pan(last, turn * (steps + 1) / steps, steps) if steps else shots

    @staticmethod
    def _pan(shot, turn, count):
        """`count` more pictures from the same spot, spread evenly inside a turn."""
        return [Shot(shot.lat, shot.lng, (shot.heading + turn * i / (count + 1)) % 360, shot.along,
                     shot.source, shot.fov, captured=shot.captured) for i in range(1, count + 1)]

    def _tile(self, panorama, heading, fov):
        response = self.session.get(STREET_VIEW_URL, timeout=30, params={
            "pano": panorama, "size": f"{TILE}x{TILE}", "heading": f"{heading % 360:.2f}",
            "fov": f"{fov:g}", "pitch": 0, "return_error_code": "true", "key": self.api_key})
        if response.status_code == 403:
            raise ImageryError(f"Google Street View refused the request: {response.text[:200]}")
        response.raise_for_status()
        return cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)

    def fetch(self, shot):
        if not self.high:
            return self._tile(shot.source, shot.heading, shot.fov)
        tiles = [self._tile(shot.source, shot.heading + yaw, PAIR_FOV) for yaw in (-PAIR_YAW, PAIR_YAW)]
        if any(tile is None for tile in tiles):
            return None
        return join_tiles(*tiles)
