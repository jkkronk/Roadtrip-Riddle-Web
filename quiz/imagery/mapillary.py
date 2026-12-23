"""Pictures from Mapillary, whose open licence (CC BY-SA) allows them to be reused in a video."""
import math
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from quiz.geo import angle_diff
from quiz.imagery.base import ImageryError, Provider, Shot

IMAGES_URL = "https://graph.mapillary.com/images"
FIELDS = "id,sequence,captured_at,computed_compass_angle,compass_angle,computed_geometry,geometry," \
         "camera_type,camera_parameters,thumb_2048_url"


class Mapillary(Provider):
    name = "mapillary"
    credit = "Imagery © Mapillary contributors, CC BY-SA"

    max_off_road = 20.0  # metres between the picture and the route
    max_off_heading = 40.0  # degrees between the picture and the direction of travel
    sequence_change = 1.2  # how much worse a picture may be to stay with the same car

    def __init__(self, token):
        super().__init__()
        self.token = token
        self._urls = {}

    def _images_in(self, box):
        south, west, north, east = box
        response = self.session.get(IMAGES_URL, timeout=40, params={
            "fields": FIELDS, "bbox": f"{west:.6f},{south:.6f},{east:.6f},{north:.6f}",
            "is_pano": "false", "limit": 1000}, headers={"Authorization": f"OAuth {self.token}"})
        if response.status_code in (400, 401, 403):
            raise ImageryError(f"Mapillary refused the request: {response.text[:200]}")
        response.raise_for_status()
        return response.json().get("data", [])

    @staticmethod
    def _boxes(route, distances, stretch=350.0, margin=25.0):
        """Small search areas that together cover the part of the route being driven."""
        start, end = min(distances), max(distances)
        count = max(1, math.ceil((end - start) / stretch))
        edges = np.linspace(start, end, count + 1)
        for a, b in zip(edges, edges[1:]):
            points = [route.at(d) for d in np.linspace(a, b, 12)]
            lats, lngs = zip(*points)
            pad_lat = margin / 110_540
            pad_lng = margin / (111_320 * math.cos(math.radians(lats[0])))
            yield min(lats) - pad_lat, min(lngs) - pad_lng, max(lats) + pad_lat, max(lngs) + pad_lng

    def _candidates(self, route, distances):
        """Every picture that was taken on the route while driving the same way."""
        with ThreadPoolExecutor(self.workers) as pool:
            batches = list(pool.map(self._images_in, self._boxes(route, distances)))
        candidates = {}
        for image in (image for batch in batches for image in batch):
            geometry = image.get("computed_geometry") or image.get("geometry")
            compass = image.get("computed_compass_angle", image.get("compass_angle"))
            url = image.get("thumb_2048_url")
            if not geometry or compass is None or not url or image.get("camera_type") in ("fisheye", "spherical"):
                continue
            lng, lat = geometry["coordinates"][:2]
            along, off = route.locate((lat, lng))
            turned = abs(angle_diff(route.heading_at(along), compass))
            if off > self.max_off_road or turned > self.max_off_heading:
                continue
            focal = (image.get("camera_parameters") or [0.85])[0] or 0.85
            candidates[image["id"]] = {
                "id": image["id"], "lat": lat, "lng": lng, "heading": compass % 360, "along": along,
                "sequence": image.get("sequence"), "captured": image.get("captured_at"),
                "fov": min(110.0, max(40.0, math.degrees(2 * math.atan(0.5 / focal)))),
                "cost": off / self.max_off_road + turned / self.max_off_heading,
            }
            self._urls[image["id"]] = url
        return sorted(candidates.values(), key=lambda c: c["along"])

    def scout(self, route, distances, look_at=None):
        """
        Pick one picture per point with the least visual jumping between them.

        Taking the nearest picture each time would hop between cars, seasons and
        weather. This finds the cheapest path through all candidates instead,
        where switching to another contributor's sequence has a price.
        """
        candidates = self._candidates(route, distances)
        gaps = np.diff(distances) if len(distances) > 1 else np.array([20.0])
        reaches = np.append(gaps, gaps[-1]) * 0.75
        layers = []
        for wanted, reach in zip(distances, reaches):
            near = [c for c in candidates if abs(c["along"] - wanted) <= max(6.0, reach)]
            near.sort(key=lambda c: c["cost"] + abs(c["along"] - wanted) / max(6.0, reach))
            if near:
                layers.append((wanted, max(6.0, reach), near[:16]))
        if not layers:
            return []

        best = []  # per layer: (total cost, index into the previous layer)
        for depth, (wanted, reach, options) in enumerate(layers):
            row = []
            for option in options:
                own = option["cost"] + abs(option["along"] - wanted) / reach
                if depth == 0:
                    row.append((own, None))
                    continue
                arrivals = []
                for i, before in enumerate(layers[depth - 1][2]):
                    step = option["along"] - before["along"]
                    price = 0.0 if option["sequence"] == before["sequence"] else self.sequence_change
                    price += 6.0 if step < 2 else 0.0  # standing still or reversing
                    arrivals.append((best[-1][i][0] + own + price, i))
                row.append(min(arrivals))
            best.append(row)

        chosen, index = [], min(range(len(best[-1])), key=lambda i: best[-1][i][0])
        for depth in range(len(layers) - 1, -1, -1):
            chosen.append(layers[depth][2][index])
            index = best[depth][index][1]
        chosen.reverse()

        shots, used, furthest = [], set(), -math.inf
        for c in chosen:
            if c["id"] in used or c["along"] < furthest + 2:
                continue
            used.add(c["id"])
            furthest = c["along"]
            shots.append(Shot(c["lat"], c["lng"], c["heading"], c["along"], c["id"], c["fov"],
                              captured=str(c["captured"] or "")))
        return shots

    def _url(self, image_id):
        """Where to download a picture. Links expire, so they are looked up again when resuming."""
        if image_id not in self._urls:
            response = self.session.get(f"{IMAGES_URL.rsplit('/', 1)[0]}/{image_id}", timeout=20,
                                        params={"fields": "thumb_2048_url"},
                                        headers={"Authorization": f"OAuth {self.token}"})
            response.raise_for_status()
            self._urls[image_id] = response.json()["thumb_2048_url"]
        return self._urls[image_id]

    def fetch(self, shot):
        response = self.session.get(self._url(shot.source), timeout=40)
        response.raise_for_status()
        image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return None
        width = 1600
        if image.shape[1] > width:
            image = cv2.resize(image, (width, round(image.shape[0] * width / image.shape[1])),
                               interpolation=cv2.INTER_AREA)
        return image
