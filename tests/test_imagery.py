import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import requests

from quiz.geo import Route, angle_diff, distance_m, offset
from quiz.imagery import DemoRoad, GoogleStreetView, ImageryError, Mapillary, PictureFolder, Provider, Shot, choose_provider
from quiz.imagery.google import PAIR_FOV, PAIR_YAW, TILE, WIDE_FOV, join_tiles

START = (53.35, -6.26)
STRAIGHT = Route([START, offset(START, 0, 1000)])


class Reply:
    def __init__(self, data=None, status=200, content=b"", text=""):
        self.data, self.status_code, self.content, self.text = data, status, content, text

    def json(self):
        return self.data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


def google(answer, quality="high"):
    """A Google provider whose requests are answered by a function."""
    provider = GoogleStreetView("secret-key", quality)
    provider.session = SimpleNamespace(get=lambda url, params, timeout: answer(url, params))
    return provider


def street(url, params, spacing=10, owner="© Google"):
    """Street View coverage with a panorama every `spacing` metres of the straight road."""
    lat, lng = map(float, params["location"].split(","))
    along = round(distance_m(START, (lat, lng)) / spacing) * spacing
    spot = offset(START, 0, along)
    return Reply({"status": "OK", "pano_id": f"pano-{along}", "copyright": owner, "date": "2024-05",
                  "location": {"lat": spot[0], "lng": spot[1]}})


# Google


def test_google_takes_every_panorama_once():
    shots = google(street).scout(STRAIGHT, [100, 102, 104, 120, 140])
    assert [s.source for s in shots] == ["pano-100", "pano-120", "pano-140"]
    assert all(abs(angle_diff(s.heading, 0)) < 2 for s in shots)


def test_google_skips_visitors_photos_and_gaps():
    assert google(lambda u, p: street(u, p, owner="© A visitor")).scout(STRAIGHT, [100, 200]) == []
    assert google(lambda u, p: Reply({"status": "ZERO_RESULTS"})).scout(STRAIGHT, [100, 200]) == []


def test_google_refusing_the_key_stops_the_build():
    with pytest.raises(ImageryError, match="REQUEST_DENIED not enabled"):
        google(lambda u, p: Reply({"status": "REQUEST_DENIED", "error_message": "not enabled"})).scout(STRAIGHT, [100])


def test_the_camera_swings_round_a_corner():
    provider = google(street)
    corner = [Shot(*START, heading=0, along=0, source="a"), Shot(*START, heading=80, along=20, source="b")]
    turned = provider._soften_turns(corner)
    steps = [abs(angle_diff(a.heading, b.heading)) for a, b in zip(turned, turned[1:])]
    assert max(steps) <= provider.max_turn + 0.1
    assert turned[0] is corner[0] and turned[-1] is corner[-1]


def test_it_looks_at_the_landmark_on_arrival():
    landmark = offset(offset(START, 0, 140), 90, 100)  # a hundred metres to the right
    shots = google(street).scout(STRAIGHT, [100, 120, 140], look_at=landmark)
    assert abs(angle_diff(shots[-1].heading, 90)) < 6
    assert {s.source for s in shots[3:]} == {"pano-140"}


def scenery(x, y, z):
    """Colour of the world in a direction, smooth enough to survive resampling."""
    yaw, pitch = np.arctan2(x, z), np.arctan2(y, np.hypot(x, z))
    return np.stack([127 + 100 * np.sin(yaw * 5), 127 + 100 * np.cos(pitch * 6), 127 + 100 * np.sin(yaw * 3 + pitch * 4)],
                    axis=-1).astype(np.uint8)


def photograph(yaw, fov, width, height):
    focal = width / 2 / math.tan(math.radians(fov / 2))
    x, y = np.meshgrid((np.arange(width) + 0.5 - width / 2) / focal, (np.arange(height) + 0.5 - height / 2) / focal)
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return scenery(x * c + s, y, c - x * s)


def test_joined_tiles_equal_one_wide_photograph():
    joined = join_tiles(photograph(-PAIR_YAW, PAIR_FOV, TILE, TILE), photograph(PAIR_YAW, PAIR_FOV, TILE, TILE))
    height, width = joined.shape[:2]
    assert width > 1280
    expected = photograph(0, WIDE_FOV, width, height)
    assert np.abs(joined.astype(int) - expected.astype(int)).max() <= 2


def test_google_asks_for_two_tiles_and_joins_them():
    asked = []

    def answer(url, params):
        asked.append(float(params["heading"]))
        picture = np.random.default_rng(1).integers(0, 255, (TILE, TILE, 3), np.uint8)
        return Reply(content=cv2.imencode(".jpg", picture)[1].tobytes())

    picture = google(answer).fetch(Shot(*START, heading=10, along=0, source="pano"))
    assert sorted(asked) == [34.5, 345.5]
    assert picture.shape[1] / picture.shape[0] > 16 / 9


# Downloading


class Painter(Provider):
    name = "painter"

    def __init__(self, broken=(), blank=()):
        super().__init__()
        self.broken, self.blank, self.fetched = broken, blank, []

    def fetch(self, shot):
        self.fetched.append(shot.source)
        if shot.source in self.broken:
            raise requests.ConnectionError("no")
        if shot.source in self.blank:
            return np.full((90, 160, 3), 228, np.uint8)
        return np.random.default_rng(1).integers(0, 255, (90, 160, 3), np.uint8)


def shots(count=10):
    return [Shot(*START, heading=0, along=20 * i, source=str(i)) for i in range(count)]


def test_an_interrupted_download_continues(tmp_path):
    first = Painter()
    first.download(shots()[:6], tmp_path)
    second = Painter()
    kept = second.download(shots(), tmp_path)
    assert sorted(second.fetched) == ["6", "7", "8", "9"]
    assert [s.source for s in kept] == [str(i) for i in range(10)]
    assert all((tmp_path / s.file).stat().st_size for s in kept)


def test_a_few_bad_pictures_are_left_out(tmp_path):
    kept = Painter(broken=("3",), blank=("5",)).download(shots(), tmp_path)
    assert [s.source for s in kept] == ["0", "1", "2", "4", "6", "7", "8", "9"]


def test_too_many_bad_pictures_stop_the_build(tmp_path):
    with pytest.raises(ImageryError, match="Only 6 of 10"):
        Painter(broken=("1", "2"), blank=("3", "4")).download(shots(), tmp_path)


# Mapillary


def mapillary(images, status=200):
    provider = Mapillary("token")
    provider.session = SimpleNamespace(get=lambda url, params, headers, timeout: Reply({"data": images}, status, text="bad token"))
    return provider


def snap(name, along, sequence, compass=0.0, right=3.0):
    lat, lng = offset(offset(START, 0, along), 90, right)
    return {"id": name, "sequence": sequence, "captured_at": 1, "computed_compass_angle": compass, "camera_type": "perspective",
            "computed_geometry": {"coordinates": [lng, lat]}, "camera_parameters": [0.8], "thumb_2048_url": "https://x"}


def test_mapillary_stays_with_one_car():
    calm = [snap(f"a{d}", d + 4, "a", right=6) for d in range(100, 200, 20)]
    tempting = [snap(f"b{d}", d, f"b{d}", right=4) for d in range(100, 200, 20)]  # nearer, but every one is another car
    chosen = mapillary(calm + tempting).scout(STRAIGHT, list(range(100, 200, 20)))
    assert [s.source for s in chosen] == [f"a{d}" for d in range(100, 200, 20)]


def test_mapillary_ignores_oncoming_and_far_away_pictures():
    images = [snap("ok", 100, "a"), snap("oncoming", 120, "a", compass=180), snap("next street", 140, "a", right=60)]
    assert [s.source for s in mapillary(images).scout(STRAIGHT, [100, 120, 140])] == ["ok"]


def test_mapillary_refusing_the_token():
    with pytest.raises(ImageryError, match="bad token"):
        mapillary([], status=401).scout(STRAIGHT, [100])


# Without a network


def test_folder_uses_natural_order(tmp_path):
    for number in (1, 2, 10):
        cv2.imwrite(str(tmp_path / f"frame{number}.jpg"), np.zeros((9, 16, 3), np.uint8))
    picks = PictureFolder(tmp_path, "Me").scout(None, list(range(50)))
    assert [s.source for s in picks] == ["frame1.jpg", "frame2.jpg", "frame10.jpg"]


def test_the_demo_road_changes_along_the_way():
    road = DemoRoad()
    first, last = (road.fetch(shot) for shot in road.scout(STRAIGHT, [0, 900]))
    assert first.shape == last.shape == (560, 1280, 3)
    assert np.abs(first.astype(int) - last.astype(int)).mean() > 5


def test_choosing_a_source():
    assert choose_provider(environ={"GOOGLE_API_KEY": "a", "MAPILLARY_API_TOKEN": "b"}).name == "google"
    assert choose_provider(environ={"MAPILLARY_API_TOKEN": "b"}).name == "mapillary"
    assert choose_provider("demo", {}).name == "demo"
    with pytest.raises(ImageryError, match="GOOGLE_API_KEY or MAPILLARY_API_TOKEN"):
        choose_provider(environ={})
