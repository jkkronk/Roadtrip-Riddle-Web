"""
Street pictures that anybody may use: Mapillary and Panoramax.

Both are collections that volunteers, cities and mapping agencies add to, under licences
that allow reuse in a video as long as they are credited. The roads come from OpenStreetMap.
"""
import logging
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np
import requests

from quiz.destinations import USER_AGENT
from quiz.geo import angle_diff, bearing, distance_m, smooth_headings
from quiz.imagery import lens, scenes
from quiz.imagery.base import TITLES, ImageryError, Provider, Shot, make_session

log = logging.getLogger(__name__)


@dataclass
class Picture:
    """A picture somebody took somewhere, before it is downloaded."""
    source: str
    id: str
    lat: float
    lng: float
    compass: float
    sequence: str
    captured: str = ""
    author: str = ""
    licence: str = ""
    sphere: bool = False
    fov: float = 70.0
    width: int = 0
    height: int = 0
    camera: dict = field(default_factory=dict)  # what is needed to straighten it, see `lens`
    quality: float = 0.5

    @property
    def point(self):
        return self.lat, self.lng

    @property
    def worth(self):
        """How good this kind of picture looks on an upright screen, from 0 to about 1.5."""
        if self.sphere:
            lines = self.height * 82 / 180
        else:
            lines = min(self.height, self.width * 16 / 9)
        return min(1.0, lines / 1900) + (0.25 if self.sphere else 0.0) + 0.5 * (self.quality - 0.5)


def split(box):
    south, west, north, east = box
    if north - south > (east - west) * math.cos(math.radians(south)):
        middle = (south + north) / 2
        return (south, west, middle, east), (middle, west, north, east)
    middle = (west + east) / 2
    return (south, west, north, middle), (south, middle, north, east)


class Source:
    """A collection of pictures that can be searched by area."""
    name = ""
    most = 1000  # pictures in one answer

    def __init__(self):
        self.session = make_session()
        self.session.headers["User-Agent"] = USER_AGENT
        self._urls = {}

    def search(self, box):
        """Everything in an area: (usable pictures, how many there were in the answer)."""
        raise NotImplementedError

    def look_up(self, picture_id):
        """Where to download a picture."""
        raise NotImplementedError

    def pictures_in(self, box, depth=0):
        found, total = self.search(box)
        if total < self.most or depth == 6:
            return found
        # City centres have more pictures than fit in an answer. Ask for smaller areas instead.
        return [p for half in split(box) for p in self.pictures_in(half, depth + 1)]

    def download(self, picture_id):
        url = self._urls.get(picture_id) or self.look_up(picture_id)
        response = self.session.get(url, timeout=60)
        response.raise_for_status()
        return cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)


class Mapillary(Source):
    name = "mapillary"
    licence = "CC BY-SA 4.0"
    url = "https://graph.mapillary.com"
    fields = ("id,sequence,captured_at,compass_angle,computed_compass_angle,geometry,computed_geometry,computed_rotation,"
              "camera_type,camera_parameters,width,height,creator,quality_score,thumb_original_url")

    def __init__(self, token):
        super().__init__()
        self.session.headers["Authorization"] = f"OAuth {token}"

    def search(self, box):
        south, west, north, east = box
        response = self.session.get(f"{self.url}/images", timeout=40, params={
            "fields": self.fields, "bbox": f"{west:.6f},{south:.6f},{east:.6f},{north:.6f}", "limit": self.most})
        if response.status_code in (400, 401, 403):
            raise ImageryError(f"Mapillary refused the request: {response.text[:200]}")
        response.raise_for_status()
        data = response.json().get("data", [])
        return [p for p in map(self._read, data) if p], len(data)

    def _read(self, item):
        geometry = item.get("computed_geometry") or item.get("geometry")
        compass = item.get("computed_compass_angle", item.get("compass_angle"))
        kind = item.get("camera_type")
        if not geometry or compass is None or not item.get("thumb_original_url"):
            return None
        if kind not in ("perspective", "fisheye", "spherical", "equirectangular"):
            return None
        sphere = kind in ("spherical", "equirectangular")
        width, height = item.get("width") or 0, item.get("height") or 0
        camera, fov = {}, 360.0
        if sphere:
            rotation = item.get("computed_rotation")
            # Only believe the rotation if it agrees with the compass.
            if rotation and abs(angle_diff(lens.facing(rotation), compass)) < 12:
                camera["rotation"] = rotation
        else:
            focal, k1, k2 = (list(item.get("camera_parameters") or []) + [0.0] * 3)[:3]
            camera = {"focal": min(2.0, max(0.35, focal or 0.75)), "k1": k1, "k2": k2, "fisheye": kind == "fisheye"}
            fov = lens.angle_of_view(width or 4, height or 3, **camera)
        lng, lat = geometry["coordinates"][:2]
        quality = item.get("quality_score")
        self._urls[item["id"]] = item["thumb_original_url"]
        return Picture(self.name, item["id"], lat, lng, compass % 360, str(item.get("sequence")),
                       str(item.get("captured_at") or ""), (item.get("creator") or {}).get("username", ""), self.licence,
                       sphere, fov, width, height, camera, 0.5 if quality is None else float(quality))

    def look_up(self, picture_id):
        response = self.session.get(f"{self.url}/{picture_id}", timeout=20, params={"fields": "thumb_original_url"})
        response.raise_for_status()
        return response.json()["thumb_original_url"]


class Panoramax(Source):
    """The open street picture network that OpenStreetMap France and the French mapping agency started. Needs no key."""
    name = "panoramax"
    url = "https://api.panoramax.xyz/api/search"
    licences = {"CC-BY-SA-4.0": "CC BY-SA 4.0", "CC-BY-4.0": "CC BY 4.0", "CC0-1.0": "CC0", "etalab-2.0": "Etalab 2.0"}

    def _items(self, **query):
        response = self.session.get(self.url, timeout=60, params=query)
        if response.status_code in (400, 401, 403):
            raise ImageryError(f"Panoramax refused the request: {response.text[:200]}")
        response.raise_for_status()
        return response.json().get("features", [])

    def search(self, box):
        south, west, north, east = box
        items = self._items(bbox=f"{west:.6f},{south:.6f},{east:.6f},{north:.6f}", limit=self.most)
        return [p for p in map(self._read, items) if p], len(items)

    def _read(self, item):
        facts = item.get("properties", {})
        licence = self.licences.get(facts.get("license"))
        picture = item.get("assets", {}).get("hd", {}).get("href")
        # Pictures without an open licence may be looked at, but not used.
        if not licence or not picture or facts.get("view:azimuth") is None:
            return None
        inside = facts.get("pers:interior_orientation") or {}
        width, height = (inside.get("sensor_array_dimensions") or [0, 0])[:2]
        fov = float(inside.get("field_of_view") or 70)
        sphere = fov >= 350
        if not sphere and fov > 150:
            return None
        makers = [p.get("name") for p in item.get("providers", []) if "producer" in p.get("roles", [])]
        camera = {} if sphere else {"focal": (width / max(width, height, 1) if width else 1.0) / 2 / math.tan(
            math.radians(min(fov, lens.WIDEST) / 2))}
        lng, lat = item["geometry"]["coordinates"][:2]
        self._urls[item["id"]] = picture
        return Picture(self.name, item["id"], lat, lng, float(facts["view:azimuth"]) % 360, str(item.get("collection")),
                       str(facts.get("datetime") or ""), facts.get("geovisio:producer") or (makers or [""])[0], licence,
                       sphere, fov if sphere else min(fov, lens.WIDEST), int(width or 0), int(height or 0), camera)

    def look_up(self, picture_id):
        items = self._items(ids=f'["{picture_id}"]')
        if not items:
            raise requests.HTTPError(f"Panoramax no longer has picture {picture_id}")
        return items[0]["assets"]["hd"]["href"]


class OpenStreets(Provider):
    """All open sources together, so that a road may start with one and end with the other."""
    name = "open"

    max_off_road = 22.0  # metres between a picture and the road
    max_off_heading = 35.0  # degrees between where a picture looks and where the road goes
    reach = 9_000.0  # metres of road that are searched for pictures

    def __init__(self, sources):
        super().__init__()
        self.sources = {source.name: source for source in sources}

    def _gather(self, boxes):
        """Ask every source about every area."""
        found, broken = {}, Counter()
        with ThreadPoolExecutor(self.workers) as pool:
            jobs = [(source, pool.submit(source.pictures_in, box)) for box in boxes for source in self.sources.values()]
            for source, job in jobs:
                try:
                    found.update({(p.source, p.id): p for p in job.result()})
                except requests.RequestException as error:
                    broken[source.name] += 1
                    log.warning("%s did not answer: %s", TITLES[source.name], type(error).__name__)
        if sum(broken.values()) == len(jobs) and jobs:
            raise ImageryError("None of the picture sources answered. Try again later")
        return list(found.values())

    @staticmethod
    def _boxes(route, start, end, stretch=160.0, margin=28.0):
        """Small areas that together cover a part of the road."""
        count = max(1, math.ceil((end - start) / stretch))
        edges = np.linspace(start, end, count + 1)
        for a, b in zip(edges, edges[1:]):
            lats, lngs = zip(*(route.at(d) for d in np.linspace(a, b, 9)))
            tall, wide = margin / 110_540, margin / (111_320 * math.cos(math.radians(lats[0])))
            yield min(lats) - tall, min(lngs) - wide, max(lats) + tall, max(lngs) + wide

    def plan(self, route, landmark=None):
        """
        Choose the scenes for a drive.

        :return: (shots in driving order, share of the wanted scenes that were found)
        """
        end = route.length
        # The last kilometre decides. If there is nothing there, the rest need not be searched.
        close = self._gather(self._boxes(route, max(0.0, end - 1200), end))
        if len(close) < 12:
            return [], 0.0
        pictures = close + self._gather(self._boxes(route, max(0.0, end - self.reach), max(0.0, end - 1200)))
        usable, off = [], {}
        for picture in {(p.source, p.id): p for p in pictures}.values():
            along, aside = route.locate(picture.point)
            turned = 0.0 if picture.sphere else abs(angle_diff(route.heading_at(along), picture.compass))
            if aside > self.max_off_road or turned > self.max_off_heading or picture.worth < 0.35:
                continue
            off[picture.id] = 0.5 * aside / self.max_off_road + 0.5 * turned / self.max_off_heading
            usable.append((picture, along))
        chosen = scenes.choose(usable, off, end)
        if chosen is None:
            return [], 0.0
        shots = []
        for number, (_, _, _, group) in enumerate(chosen):
            ways = smooth_headings([route.heading_at(route.locate(p.point)[0]) for p in group])
            shots += self._scene(number, [(p, way if p.sphere else p.compass) for p, way in zip(group, ways)], route)
        if landmark:
            view = scenes.landmark_view(self._gather([self._around(landmark, 190)]), landmark)
            if view:
                shots += self._scene(len(chosen), view, route)
        return shots, len(chosen) / scenes.SCENES

    @staticmethod
    def _around(point, metres):
        tall, wide = metres / 110_540, metres / (111_320 * math.cos(math.radians(point[0])))
        return point[0] - tall, point[1] - wide, point[0] + tall, point[1] + wide

    @staticmethod
    def _scene(number, views, route):
        """Shots for one scene, from (picture, compass direction to look in)."""
        along, result = route.locate(views[0][0].point)[0], []
        for i, (picture, heading) in enumerate(views):
            here, there = (views[i][0], views[i + 1][0]) if i + 1 < len(views) else (views[i - 1][0], views[i][0])
            way = bearing(here.point, there.point) if len(views) > 1 else heading
            if i:
                along += distance_m(views[i - 1][0].point, picture.point)
            result.append(Shot(
                picture.lat, picture.lng, heading, along, f"{picture.source}/{picture.id}",
                lens.VIEW if picture.sphere else picture.fov, captured=picture.captured, scene=number,
                drift=angle_diff(heading, way), author=picture.author, licence=picture.licence,
                camera={**picture.camera, **({"compass": picture.compass} if picture.sphere else {})}))
        return result

    def fetch(self, shot):
        source, _, picture_id = shot.source.partition("/")
        image = self.sources[source].download(picture_id)
        if image is None:
            return None
        if "compass" in shot.camera:
            return lens.from_sphere(image, shot.heading, shot.camera["compass"], shot.camera.get("rotation"))
        return lens.straighten(image, **shot.camera)
