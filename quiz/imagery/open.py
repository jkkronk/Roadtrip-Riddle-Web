"""
Street pictures that anybody may use: Mapillary and Panoramax.

Both are collections that volunteers, cities and mapping agencies add to, under licences
that allow reuse in a video as long as they are credited. The roads come from OpenStreetMap.
"""
import logging
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from itertools import chain

import cv2
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from quiz.destinations import USER_AGENT
from quiz.geo import angle_diff, bearing, distance_m, smooth_headings
from quiz.imagery import lens, scenes
from quiz.imagery.audition import LOOKS, judge, stands_out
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
    url: str = ""  # where to download it, if it stays in the same place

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
        self._urls, self._small = {}, {}  # where to get a picture, in full and about 1000 to 2000 pixels wide

    def search(self, box):
        """Everything in an area: (usable pictures, how many there were in the answer)."""
        raise NotImplementedError

    def look_up(self, picture_id):
        """Where to download a picture in full."""
        raise NotImplementedError

    def remember(self, picture_id, url):
        """Saves looking it up when a build goes on where an earlier one stopped."""
        self._urls.setdefault(picture_id, url)

    def pictures_in(self, box, depth=0):
        found, total = self.search(box)
        if total < self.most or depth == 6:
            return found
        # City centres have more pictures than fit in an answer. Ask for smaller areas instead.
        return [p for half in split(box) for p in self.pictures_in(half, depth + 1)]

    def download(self, picture_id, small=False):
        url = (small and self._small.get(picture_id)) or self._urls.get(picture_id) or self.look_up(picture_id)
        for attempt in range(3):
            try:
                response = self.session.get(url, timeout=60)
                break
            except (requests.exceptions.ChunkedEncodingError, requests.ConnectionError):
                # The connection broke in the middle of the picture, which the session does not try again by itself.
                if attempt == 2:
                    raise
        response.raise_for_status()
        return cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)


class Mapillary(Source):
    name = "mapillary"
    licence = "CC BY-SA 4.0"
    url = "https://graph.mapillary.com"
    fields = ("id,sequence,captured_at,compass_angle,computed_compass_angle,geometry,computed_geometry,computed_rotation,"
              "camera_type,camera_parameters,width,height,creator,quality_score,thumb_original_url,thumb_1024_url")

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
        self._urls[item["id"]], self._small[item["id"]] = item["thumb_original_url"], item.get("thumb_1024_url")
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
    catalogue = "https://api.panoramax.xyz/"
    # Most pictures are on these two. They answer the same questions, for when the catalogue of all servers is down.
    servers = "https://panoramax.ign.fr/", "https://panoramax.openstreetmap.fr/"
    licences = {"CC-BY-SA-4.0": "CC BY-SA 4.0", "CC-BY-4.0": "CC BY 4.0", "CC0-1.0": "CC0", "etalab-2.0": "Etalab 2.0"}

    def __init__(self):
        super().__init__()
        self._catalogue_down = False
        # There is something to fall back on, so do not wait for it for long.
        self.session.mount(self.catalogue, HTTPAdapter(pool_maxsize=8, max_retries=Retry(
            total=1, read=0, backoff_factor=0.6, status_forcelist=(429, 502, 503, 504), raise_on_status=False)))

    def _ask(self, server, query, patience):
        response = self.session.get(f"{server}api/search", timeout=patience, params=query)
        if response.status_code in (400, 401, 403):
            raise ImageryError(f"Panoramax refused the request: {response.text[:200]}")
        response.raise_for_status()
        return response.json().get("features", [])

    def _items(self, **query):
        if not self._catalogue_down:
            try:
                return self._ask(self.catalogue, query, 25)
            except requests.RequestException as error:
                if not self._catalogue_down:
                    log.warning("The catalogue of Panoramax did not answer (%s), asking its two largest servers", type(error).__name__)
                self._catalogue_down = True
        found, trouble = [], []
        for server in self.servers:
            try:
                found += self._ask(server, query, 40)
            except requests.RequestException as error:
                trouble.append(error)
        if len(trouble) == len(self.servers):
            raise trouble[0]
        return found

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
        self._urls[item["id"]], self._small[item["id"]] = picture, item["assets"].get("sd", {}).get("href")
        return Picture(self.name, item["id"], lat, lng, float(facts["view:azimuth"]) % 360, str(item.get("collection")),
                       str(facts.get("datetime") or ""), facts.get("geovisio:producer") or (makers or [""])[0], licence,
                       sphere, fov if sphere else min(fov, lens.WIDEST), int(width or 0), int(height or 0), camera, url=picture)

    def look_up(self, picture_id):
        items = self._items(ids=picture_id)
        if not items:
            raise requests.HTTPError(f"Panoramax no longer has picture {picture_id}")
        return items[0]["assets"]["hd"]["href"]


class OpenStreets(Provider):
    """All open sources together, so that a road may start with one and end with the other."""
    name = "open"

    max_off_road = 22.0  # metres between a picture and the road
    max_off_heading = 35.0  # degrees between where a picture looks and where the road goes
    reach = 9_000.0  # metres of road that are searched for pictures
    rounds = 10  # how often scenes are swapped for better ones
    lowest_mark = 0.3  # scenes below this are never used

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

    def plan(self, route, landmark=None, height=0.0):
        """
        Choose the scenes for a drive.

        :return: (shots in driving order, how good the drive is from 0 to 1)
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
        chosen = self._cast(usable, off, route)
        if not chosen:
            return [], 0.0
        shots = []
        for number, (group, _, floor) in enumerate(chosen):
            shots += [replace(shot, floor=floor) for shot in self._drive_through(number, group, route)]
        if landmark:
            shots += self._arrival(len(chosen), landmark, height, route)
        return shots, sum(mark for _, mark, _ in chosen) / scenes.SCENES

    def _cast(self, usable, off, route):
        """
        Choose scenes, look at them, and swap the ones that disappoint: [(pictures, mark, floor)]. See `judge`.

        Scenes by the same car on the same day tend to look alike, so one bad scene also counts against its neighbours.
        """
        seen, cars, known = {}, defaultdict(lambda: [0.8]), {}

        def key(group):
            return group[0].id, group[-1].id

        def guess(group):
            car = cars[group[0].source, group[0].sequence]
            return float(np.mean([seen.get(p.id, sum(car) / len(car)) for p in group]))

        def taste(group):
            mark = guess(group)
            return None if mark < self.lowest_mark else mark

        for _ in range(self.rounds):
            chosen = scenes.choose(usable, off, route.length, taste)
            fresh = [group for group in chosen or [] if key(group) not in known]
            if not fresh:
                break
            for group, (mark, floor) in zip(fresh, self._audition([self._drive_through(0, g, route) for g in fresh])):
                known[key(group)] = mark, floor
                cars[group[0].source, group[0].sequence].append(mark)
                for picture in group:
                    seen[picture.id] = min(mark, seen.get(picture.id, 1.0))
        else:
            chosen = scenes.choose(usable, off, route.length, lambda g: taste(g) if key(g) in known else None)
        return [(group, *known[key(group)]) for group in chosen or []]

    def _look(self, casts):
        """A few small pictures for each of these lists of shots: [[(shot, picture)]]."""
        def small(shot):
            try:
                return shot, self.fetch(shot, small=True)
            except (requests.RequestException, cv2.error) as error:
                log.warning("No picture to judge: %s", type(error).__name__)
                return shot, None

        picks = [[shots[i] for i in np.unique(np.linspace(0, len(shots) - 1, LOOKS).round().astype(int))] for shots in casts]
        with ThreadPoolExecutor(self.workers) as pool:
            views = iter(list(pool.map(small, [shot for pick in picks for shot in pick])))
        return [[view for view in [next(views) for _ in pick] if view[1] is not None] for pick in picks]

    def _audition(self, casts):
        """What `judge` says about each of these lists of shots."""
        still = []
        for shots in casts:
            if "compass" in shots[0].camera:
                # All of them turned by the same angle, so that the car itself is in the same place in every picture.
                turn = float(np.median([angle_diff(s.camera["compass"], s.heading) for s in shots]))
                shots = [replace(s, heading=(s.camera["compass"] + turn) % 360) for s in shots]
            still.append(shots)
        return [judge([view for _, view in looks], shots[0].fov, "compass" in shots[0].camera)
                for shots, looks in zip(casts, self._look(still))]

    def _drive_through(self, number, group, route):
        """Shots that look where the car goes."""
        ways = scenes.directions(group, [route.heading_at(route.locate(p.point)[0]) for p in group])
        return self._scene(number, [(p, way if p.sphere else p.compass) for p, way in zip(group, ways)], route)

    def _arrival(self, number, landmark, height, route):
        """A last scene that looks at the landmark, or nothing."""
        spots = self._gather([self._around(landmark, scenes.farthest(height))])
        for shots in chain(self._towers(number, spots, landmark, height, route), self._close_ups(number, spots, landmark, route)):
            mark, floor = self._audition([shots])[0]
            if mark >= self.lowest_mark:
                # A 360 degree picture that is turned towards the landmark has the car in a different place each time.
                turned = any("compass" in shot.camera and abs(shot.drift) > 8 for shot in shots)
                return [replace(shot, floor=min(floor, 0.75) if turned else floor) for shot in shots]
        return []

    def _views(self, number, spots, landmark, height, route, count, apart):
        """Different scenes that look towards the landmark, the most promising first."""
        for _ in range(count):
            view = scenes.landmark_view(spots, landmark, height)
            if view is None:
                break
            yield [shot if "compass" in shot.camera else
                   replace(shot, aim=round(angle_diff(shot.heading, bearing((shot.lat, shot.lng), landmark)), 1))
                   for shot in self._scene(number, view, route)]
            middle = view[len(view) // 2][0].point
            spots = [p for p in spots if distance_m(p.point, middle) > apart]

    def _towers(self, number, spots, landmark, height, route):
        """Scenes from further away, for tall landmarks. Only those in which one can really see it, the best first."""
        if not height:
            return []
        views = list(self._views(number, spots, landmark, height, route, 14, 45))
        clear = []
        for shots, looks in zip(views, self._look(views)):
            seen = [stands_out(view, shot.fov, math.degrees(math.atan(height / distance_m((shot.lat, shot.lng), landmark))))
                    for shot, view in looks]
            if seen and np.mean(seen) > 0.55:
                clear.append((float(np.mean(seen)), shots))
        return [shots for _, shots in sorted(clear, key=lambda item: -item[0])]

    def _close_ups(self, number, spots, landmark, route):
        yield from self._views(number, spots, landmark, 0.0, route, 4, 20)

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
                drift=angle_diff(heading, way), author=picture.author, licence=picture.licence, url=picture.url,
                camera={**picture.camera, **({"compass": picture.compass} if picture.sphere else {})}))
        return result

    def fetch(self, shot, small=False):
        source, _, picture_id = shot.source.partition("/")
        if shot.url:
            self.sources[source].remember(picture_id, shot.url)
        image = self.sources[source].download(picture_id, small)
        if image is None:
            return None
        if "compass" in shot.camera:
            return lens.from_sphere(image, shot.heading, shot.camera["compass"], shot.camera.get("rotation"))
        return lens.straighten(image, **shot.camera)
