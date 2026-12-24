import math
import zlib
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import requests

from quiz.geo import Route, angle_diff, bearing, distance_m, offset
from quiz.imagery import DemoRoad, ImageryError, PictureFolder, Provider, Shot, choose_provider, credit_for, lens, scenes
from quiz.imagery.audition import judge, stands_out
from quiz.imagery.open import Mapillary, OpenStreets, Panoramax, Picture, Source

START = (53.35, -6.26)
STRAIGHT = Route([START, offset(START, 0, 9000)])
END = STRAIGHT.points[-1]


class Reply:
    def __init__(self, data=None, status=200, text=""):
        self.data, self.status_code, self.text = data, status, text

    def json(self):
        return self.data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


# Lenses


def scenery(x, y, z):
    """Colour of the world in a direction, smooth enough to survive resampling."""
    yaw, pitch = np.arctan2(x, z), np.arctan2(y, np.hypot(x, z))
    return np.stack([127 + 100 * np.sin(yaw * 5), 127 + 100 * np.cos(pitch * 6), 127 + 100 * np.sin(yaw * 3 + pitch * 4)],
                    axis=-1).astype(np.uint8)


def photograph(yaw, fov, size):
    return scenery(*lens.look(yaw, size, fov))


def sphere(compass=0.0, rotation=None, width=2400):
    """A 360 degree picture. Seen from it, north is where `scenery` has its middle."""
    yaw, pitch = np.meshgrid((np.arange(width) + 0.5) / width * 2 * np.pi - np.pi, (np.arange(width // 2) + 0.5) / width * 2 * np.pi - np.pi / 2)
    x, y, z = np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)
    if rotation is None:
        c, s = math.cos(math.radians(compass)), math.sin(math.radians(compass))
        return scenery(x * c + z * s, y, z * c - x * s)
    east, north, up = np.moveaxis(np.stack([x, y, z], -1) @ lens.rotation_from(rotation), -1, 0)
    return scenery(east, -up, north)


def apart(a, b):
    return np.abs(a.astype(int) - b.astype(int)).mean()


@pytest.mark.parametrize("heading,compass", [(0, 0), (90, 0), (350, 20), (10, 190)])
def test_a_view_from_a_360_degree_picture(heading, compass):
    view = lens.from_sphere(sphere(compass), heading, compass)
    assert view.shape[0] == view.shape[1]
    assert apart(view, photograph(heading, lens.VIEW, view.shape[1::-1])) < 1.5


def test_a_crooked_360_degree_camera_is_put_upright():
    upright = cv2.Rodrigues(np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]))[0].ravel()  # looks north
    assert lens.facing(upright) == pytest.approx(0, abs=0.1)
    tilt = lens.rotation_from([0.12, 0.3, 0.08]) @ lens.rotation_from(upright)
    crooked = cv2.Rodrigues(tilt)[0].ravel()
    view = lens.from_sphere(sphere(rotation=crooked), 40, lens.facing(crooked), crooked)
    assert apart(view, photograph(40, lens.VIEW, view.shape[1::-1])) < 1.5


@pytest.mark.parametrize("size,focal,k1,k2,fisheye", [((1200, 900), 0.8, 0, 0, False), ((1200, 900), 0.6, -0.12, 0.02, False),
                                                      ((900, 1200), 0.6, -0.1, 0, False), ((1200, 900), 0.5, 0.02, 0, True)])
def test_lens_distortion_is_taken_out(size, focal, k1, k2, fisheye):
    x, y = np.meshgrid(np.arange(size[0]) + 0.5 - size[0] / 2, np.arange(size[1]) + 0.5 - size[1] / 2)
    seen, radii = np.hypot(x, y) / (focal * max(size)), np.linspace(0, 3, 5000)
    bent = lens._bend(radii, k1, k2, fisheye)
    top = int(np.argmax(np.diff(bent, append=-1) <= 0))
    true = np.interp(seen, bent[:top + 1], radii[:top + 1])
    scale = true / np.maximum(seen, 1e-9) / (focal * max(size))
    distorted = scenery(x * scale, y * scale, np.ones_like(x))
    plain = lens.straighten(distorted, focal, k1, k2, fisheye)
    fov = lens.angle_of_view(*size, focal, k1, k2, fisheye)
    assert 40 < fov <= lens.WIDEST + 0.01
    assert apart(plain, photograph(0, fov, size)) < 2


# Choosing scenes


def snap(along, car="a", compass=0.0, right=3.0, sphere=False, **more):
    point = offset(offset(START, 0, along), 90, right) if right else offset(START, 0, along)
    more = {"fov": 360.0 if sphere else 75.0, "width": 5760 if sphere else 3000, "height": 2880 if sphere else 2250,
            "licence": "CC BY-SA 4.0", **more}
    return Picture("mapillary", f"{car}-{along}-{compass}", *point, compass, car, captured=f"{along:06.0f}", author=f"driver {car}",
                   sphere=sphere, camera={} if sphere else {"focal": 0.7}, **more)


def street(name, size=(400, 300)):
    """A picture with something to see everywhere, and different things for each name."""
    random = np.random.default_rng(zlib.crc32(name.encode()))
    noise = cv2.GaussianBlur(random.integers(0, 255, (size[1], size[0], 3), np.uint8), (0, 0), size[0] / 200).astype(np.float32)
    return np.clip(125 + (noise - noise.mean()) * 24 / noise.std(), 0, 255).astype(np.uint8)


class Shelf(Source):
    """A collection of pictures in memory."""
    name = "mapillary"

    def __init__(self, pictures, looks=lambda picture: street(picture.id, (800, 400) if picture.sphere else (400, 300))):
        super().__init__()
        self.pictures, self.looks, self.asked = pictures, looks, 0

    def download(self, picture_id, small=False):
        return self.looks(next(p for p in self.pictures if p.id == picture_id))

    def search(self, box):
        self.asked += 1
        south, west, north, east = box
        found = [p for p in self.pictures if south <= p.lat <= north and west <= p.lng <= east]
        return found, len(found)


def drive(start, end, step=6, car="a", **more):
    return [snap(along, car, **more) for along in np.arange(start, end, step)]


def test_a_drive_has_six_scenes_and_ends_in_the_city():
    shots, mark = OpenStreets([Shelf(drive(0, 9000))]).plan(STRAIGHT)
    assert mark > 0.9
    groups = {}
    for shot in shots:
        groups.setdefault(shot.scene, []).append(shot.along)
    assert list(groups) == [0, 1, 2, 3, 4, 5]
    for places in groups.values():
        steps = np.diff(places)
        assert len(places) >= 4 and 0 < steps.min() and steps.max() <= scenes.WIDEST_GAP
        assert places[-1] - places[0] <= scenes.LONGEST + 1
    ends = [places[-1] for places in groups.values()]
    assert ends == sorted(ends) and ends[-1] > 8800 and ends[0] < 4500


def test_every_scene_is_by_one_car_and_looks_ahead():
    cars = [*drive(6000, 8400, car="a"), *drive(6003, 9000, car="b", right=5.0), *drive(6000, 9000, 5, "oncoming", compass=180),
            *drive(6000, 9000, 5, "next street", right=60)]
    shots, _ = OpenStreets([Shelf(cars)]).plan(STRAIGHT)
    authors = {}
    for shot in shots:
        authors.setdefault(shot.scene, set()).add(shot.author)
    assert all(len(names) == 1 for names in authors.values())
    assert set.union(*authors.values()) <= {"driver a", "driver b"}


def test_a_360_degree_picture_is_turned_down_the_road():
    shots, _ = OpenStreets([Shelf(drive(5000, 9000, sphere=True, compass=250))]).plan(STRAIGHT)
    assert all(abs(angle_diff(s.heading, 0)) < 2 and abs(s.drift) < 3 and s.fov == lens.VIEW for s in shots)
    assert shots[0].camera["compass"] == 250


def test_scattered_pictures_are_not_a_drive():
    assert OpenStreets([Shelf(drive(0, 9000, 30))]).plan(STRAIGHT) == ([], 0.0)


def test_an_empty_city_centre_is_noticed_early():
    shelf = Shelf(drive(0, 7500))
    assert OpenStreets([shelf]).plan(STRAIGHT) == ([], 0.0)
    assert shelf.asked < 12


def test_the_last_scene_looks_at_the_landmark():
    landmark = offset(END, 90, 70)
    square = [Picture("mapillary", f"s{n}", *offset(offset(END, 90, 10), 0, n * 5 - 20), 0.0, "s", f"{n}", sphere=True, fov=360.0,
                      width=5760, height=2880) for n in range(9)]
    shots, _ = OpenStreets([Shelf(drive(0, 9000) + square)]).plan(STRAIGHT, landmark)
    last = [shot for shot in shots if shot.scene == shots[-1].scene]
    assert {shot.source.split("/")[1][0] for shot in last} == {"s"} and last[0].scene == 6
    assert all(abs(angle_diff(shot.heading, bearing((shot.lat, shot.lng), landmark))) < 12 for shot in last)


def test_a_plain_picture_has_to_look_at_the_landmark_already():
    landmark = offset(END, 0, 100)
    ahead = [snap(9000 + n * 5, "s", right=0) for n in range(6)]
    assert len(scenes.landmark_view(ahead, landmark)) == 6
    assert scenes.landmark_view([snap(9000 + n * 5, "s", compass=90.0, right=0) for n in range(6)], landmark) is None


# Looking at them before they are used


def views(change=lambda image: None, size=(500, 500)):
    result = [street(f"view {n}", size) for n in range(5)]
    for image in result:
        change(image)
    return result


def paint(rows, colour, columns=slice(None)):
    def change(image):
        image[rows, columns] = colour
    return change


def test_a_good_scene_gets_a_good_mark():
    mark, floor = judge(views(), 100)
    assert mark > 0.95 and floor == 1


@pytest.mark.parametrize("change", [paint(slice(None), 255), paint(slice(None), 8), paint(slice(200, None), 252)])
def test_burnt_out_and_black_pictures_are_useless(change):
    assert judge(views(change), 100)[0] == 0


def test_a_scene_loses_marks_for_the_car_and_for_having_nothing_to_see():
    mark, floor = judge(views(paint(slice(350, None), 30)), 100)
    assert floor == pytest.approx(0.7, abs=0.03) and mark > 0.9
    mark, floor = judge(views(paint(slice(305, None), 30)), 100)
    assert floor == pytest.approx(0.61, abs=0.03) and 0.3 < mark < 0.9
    assert judge(views(paint(slice(0, 270), 170)), 100)[0] < 0.6


def test_dirt_on_the_lens_is_noticed():
    def dirt(image):
        clear = image.copy()
        cv2.ellipse(image, (250, 280), (60, 120), 0, 0, 360, (140, 140, 140), -1)
        image[:] = cv2.addWeighted(image, 0.9, clear, 0.1, 0)
    assert judge(views(dirt), 100)[0] < 0.5


def test_equipment_in_the_sky_of_every_360_degree_picture_is_noticed():
    def rig(image):
        cv2.ellipse(image, (250, 0), (110, 110), 0, 0, 180, (30, 30, 30), -1)
        cv2.ellipse(image, (250, 0), (70, 70), 0, 0, 180, (220, 220, 220), -1)
    assert judge(views(rig), 100, sphere=True)[0] < 0.3 < judge(views(), 100, sphere=True)[0]


def test_bad_scenes_are_swapped_for_better_ones():
    # The first car takes the larger pictures, in the middle of the road. But they are all white.
    cars = [*drive(0, 9000, 5, "white", right=0), *drive(2, 9000, 6, "fine", right=8.0, width=1600, height=1200)]
    blank = np.full((300, 400, 3), 255, np.uint8)
    shots, mark = OpenStreets([Shelf(cars, lambda p: blank if p.sequence == "white" else street(p.id))]).plan(STRAIGHT)
    assert {shot.author for shot in shots} == {"driver fine"} and len({shot.scene for shot in shots}) == 6
    assert mark > 0.9 and {shot.floor for shot in shots} == {1.0}


def test_nothing_is_made_of_pictures_that_are_all_bad():
    blank = np.full((300, 400, 3), 255, np.uint8)
    assert OpenStreets([Shelf(drive(0, 9000), lambda p: blank)]).plan(STRAIGHT) == ([], 0.0)


def test_a_landmark_nobody_can_see_is_left_out():
    landmark = offset(END, 0, 100)
    square = [snap(9000 + n * 5, "s", right=0) for n in range(8)]
    shelf = Shelf([*drive(0, 8950), *square], lambda p: np.zeros((300, 400, 3), np.uint8) if p.sequence == "s" else street(p.id))
    assert {shot.author for shot in OpenStreets([shelf]).plan(STRAIGHT, landmark)[0]} == {"driver a"}


def test_a_tall_landmark_is_seen_from_further_away():
    landmark = offset(END, 0, 0)
    spots = [snap(9000 - away, "s", right=0, sphere=True) for away in range(30, 420, 5)]

    def middle(height):
        return np.median([distance_m(p.point, landmark) for p, _ in scenes.landmark_view(spots, landmark, height)])
    assert middle(0) < 100 and 200 < middle(330) < 400


def tower(visible, clouds=0):
    """A street with houses on both sides, and a tower at its end that reaches 40 degrees up."""
    image = street(f"clouds {clouds}", (500, 500)).astype(np.float32)
    image[:300] = 215 + (image[:300] - 125) * clouds
    image = np.clip(image, 0, 255).astype(np.uint8)
    if visible:
        cv2.fillPoly(image, [np.array([[247, 75], [255, 75], [275, 260], [227, 260]])], (60, 75, 90))
    cv2.fillPoly(image, [np.array([[0, 60], [150, 215], [350, 215], [500, 60], [500, 260], [0, 260]])], (80, 90, 100))
    return image


@pytest.mark.parametrize("clouds", [0, 0.6])
def test_a_tower_is_recognised_against_the_sky(clouds):
    assert stands_out(tower(True, clouds), 100, 40) > 0.7
    assert stands_out(tower(False, clouds), 100, 40) < 0.4


def test_the_last_scene_is_taken_from_where_the_tower_can_be_seen():
    landmark = offset(END, 0, 150)
    # One car went closer along the street, where trees are in the way. The other one was further away.
    hidden = [snap(9000 - n * 5, "hidden", right=0) for n in range(9)]
    clear = [snap(8960 - n * 5, "clear", right=60, compass=-10) for n in range(9)]

    def looks(picture):
        return tower(picture.sequence == "clear")[60:435] if picture.sequence in ("clear", "hidden") else street(picture.id)
    shots, _ = OpenStreets([Shelf([*drive(0, 8800), *hidden, *clear], looks)]).plan(STRAIGHT, landmark, 160)
    last = [shot for shot in shots if shot.scene == 6]
    assert {shot.author for shot in last} == {"driver clear"}
    assert all(abs(angle_diff(shot.heading + shot.aim, bearing((shot.lat, shot.lng), landmark))) < 0.2 for shot in last)


def test_corners_are_avoided():
    corner = offset(START, 0, 1000)
    points = [offset(START, 0, n * 6) for n in range(166)] + [offset(corner, 90, n * 6) for n in range(12)]
    pictures = [(Picture("mapillary", str(n), *point, 0.0, "s", width=3000, height=2250), n * 6.0) for n, point in enumerate(points)]
    chosen = scenes.choose(pictures, {p.id: 0.0 for p, _ in pictures}, 1100, count=4)
    assert all(int(group[-1].id) <= 168 for group in chosen)


def test_the_view_follows_the_car_around_a_corner():
    corner = offset(START, 0, 60)
    around = [offset(START, 0, n * 6) for n in range(10)] + [offset(corner, 90, n * 6) for n in range(1, 10)]
    group = [Picture("mapillary", str(n), *point, 0.0, "s", sphere=True) for n, point in enumerate(around)]
    ways = scenes.directions(group, [0.0] * len(group))
    assert abs(angle_diff(ways[0], 0)) < 1 and abs(angle_diff(ways[-1], 90)) < 1
    assert max(abs(angle_diff(a, b)) for a, b in zip(ways, ways[1:])) < 35


# The two collections


def mapillary(images, status=200):
    source = Mapillary("token")
    source.session = SimpleNamespace(get=lambda url, params, timeout: Reply({"data": images}, status, "bad token"))
    return source


def image(**more):
    return {"id": "1", "sequence": "s", "captured_at": 1, "compass_angle": 80, "computed_compass_angle": 90.0,
            "camera_type": "perspective", "computed_geometry": {"coordinates": [-6.26, 53.35]}, "width": 4000, "height": 3000,
            "camera_parameters": [0.8, 0.01, 0.0], "creator": {"username": "anna"}, "thumb_original_url": "https://x", **more}


def test_reading_mapillary():
    (flat, round_), total = mapillary([image(), image(id="2", camera_type="spherical"), image(id="3", thumb_original_url=None),
                                       image(id="4", camera_type="brown")]).search((0, 0, 1, 1))
    assert total == 4
    assert (flat.author, flat.compass, flat.licence) == ("anna", 90.0, "CC BY-SA 4.0")
    assert flat.fov == pytest.approx(math.degrees(2 * math.atan(0.5 / 0.8)), abs=1.5)
    assert round_.sphere and "rotation" not in round_.camera


def test_a_rotation_that_contradicts_the_compass_is_not_used():
    north = [math.pi / 2, 0, 0]
    assert lens.facing(north) == pytest.approx(0, abs=0.01)
    pictures, _ = mapillary([image(camera_type="spherical", computed_rotation=north, computed_compass_angle=c) for c in (3.0, 90.0)]).search((0, 0, 1, 1))
    assert ["rotation" in p.camera for p in pictures] == [True, False]


def panoramax(items, status=200):
    source = Panoramax()
    source.session = SimpleNamespace(get=lambda url, params, timeout: Reply({"features": items}, status, "bad box"))
    return source


def item(**facts):
    return {"id": "p1", "collection": "c", "geometry": {"coordinates": [2.35, 48.85]}, "assets": {"hd": {"href": "https://y"}},
            "providers": [{"name": "IGN", "roles": ["producer"]}],
            "properties": {"datetime": "2025-05-01T10:00:00Z", "view:azimuth": 12, "license": "etalab-2.0",
                           "pers:interior_orientation": {"field_of_view": 360, "sensor_array_dimensions": [5760, 2880]}, **facts}}


def test_reading_panoramax():
    (picture,), _ = panoramax([item()]).search((0, 0, 1, 1))
    assert picture.sphere and (picture.author, picture.licence, picture.width) == ("IGN", "Etalab 2.0", 5760)
    (flat,), _ = panoramax([item(**{"pers:interior_orientation": {"field_of_view": 70, "sensor_array_dimensions": [4000, 3000]}})]).search((0, 0, 1, 1))
    assert lens.angle_of_view(4000, 3000, **flat.camera) == pytest.approx(70, abs=0.5)


def test_panoramax_goes_on_when_its_catalogue_is_down():
    source, asked, down = Panoramax(), [], {"api.panoramax.xyz"}

    def get(url, params, timeout):
        server = url.split("/")[2]
        asked.append(server)
        return Reply({}, 500) if server in down else Reply({"features": [{**item(), "id": server}]})
    source.session = SimpleNamespace(get=get)
    assert [p.id for p in source.search((0, 0, 1, 1))[0]] == ["panoramax.ign.fr", "panoramax.openstreetmap.fr"]
    down.add("panoramax.ign.fr")
    assert [p.id for p in source.search((0, 0, 1, 1))[0]] == ["panoramax.openstreetmap.fr"]
    assert asked.count("api.panoramax.xyz") == 1
    down.add("panoramax.openstreetmap.fr")
    with pytest.raises(requests.HTTPError):
        source.search((0, 0, 1, 1))


def test_one_panoramax_picture_is_asked_for_by_its_plain_id():
    source, asked = Panoramax(), []
    source.session = SimpleNamespace(get=lambda url, params, timeout: asked.append(params) or Reply({"features": [item()]}))
    assert source.look_up("p1") == "https://y" and asked == [{"ids": "p1"}]


@pytest.mark.parametrize("source,found", [(mapillary, image(thumb_1024_url="https://small")), (panoramax, item())])
def test_a_first_look_uses_a_small_picture(source, found):
    if source is panoramax:
        found["assets"]["sd"] = {"href": "https://small"}
    collection, asked = source([found]), []
    collection.search((0, 0, 1, 1))
    picture = cv2.imencode(".png", street("a"))[1].tobytes()
    collection.session = SimpleNamespace(get=lambda url, timeout: asked.append(url) or SimpleNamespace(
        content=picture, raise_for_status=lambda: None))
    assert collection.download(found["id"], small=True).shape == (300, 400, 3)
    collection.download(found["id"])
    assert asked[0] == "https://small" and asked[1] in ("https://x", "https://y")


def test_pictures_without_an_open_licence_are_left_alone():
    assert panoramax([item(license="proprietary"), item(license=None)]).search((0, 0, 1, 1)) == ([], 2)


def test_a_crowded_area_is_searched_in_parts():
    class Crowded(Shelf):
        most = 10

        def search(self, box):
            found, total = super().search(box)
            return found[:self.most], min(total, self.most)
    pictures = drive(0, 240, 3)
    shelf = Crowded(pictures)
    box = START[0] - 0.0001, START[1] - 0.001, START[0] + 0.003, START[1] + 0.001
    assert {p.id for p in shelf.pictures_in(box)} == {p.id for p in pictures}


def test_a_refused_token_stops_the_build():
    with pytest.raises(ImageryError, match="bad token"):
        OpenStreets([mapillary([], 401)]).plan(STRAIGHT)


def test_one_collection_may_be_down():
    class Down(Shelf):
        name = "panoramax"

        def search(self, box):
            raise requests.ConnectionError("no")
    shots, mark = OpenStreets([Shelf(drive(0, 9000)), Down([])]).plan(STRAIGHT)
    assert mark > 0.9 and shots
    with pytest.raises(ImageryError, match="None of the picture sources"):
        OpenStreets([Down([])]).plan(STRAIGHT)


def test_a_download_that_breaks_off_is_tried_again():
    source, tries = Panoramax(), []

    def get(url, timeout):
        tries.append(url)
        if len(tries) < 3:
            raise requests.exceptions.ChunkedEncodingError("broke off")
        return SimpleNamespace(content=cv2.imencode(".png", street("a"))[1].tobytes(), raise_for_status=lambda: None)
    source.session, source._urls = SimpleNamespace(get=get), {"p": "https://y"}
    assert source.download("p").shape == (300, 400, 3) and len(tries) == 3


def test_a_later_build_knows_where_the_pictures_are():
    first = panoramax([item()])
    (picture,), _ = first.search((0, 0, 1, 1))
    shot = Shot.from_dict(OpenStreets._scene(0, [(picture, 0.0)], STRAIGHT)[0].to_dict())
    later, asked = Panoramax(), []
    later.session = SimpleNamespace(get=lambda url, timeout: asked.append(url) or SimpleNamespace(
        content=cv2.imencode(".png", street("a", (800, 400)))[1].tobytes(), raise_for_status=lambda: None))
    assert OpenStreets([later]).fetch(shot) is not None and asked == ["https://y"]


def test_pictures_come_back_plain():
    source = Shelf([])
    source.download = lambda picture_id, small: sphere(0) if picture_id == "round" else photograph(0, 70, (1200, 900))
    streets = OpenStreets([source])
    view = streets.fetch(Shot(*START, 0, 0, "mapillary/round", camera={"compass": 0.0}))
    assert apart(view, photograph(0, lens.VIEW, view.shape[1::-1])) < 1.5
    assert streets.fetch(Shot(*START, 0, 0, "mapillary/flat", camera={"focal": 0.7})).shape == (900, 1200, 3)


def test_credits():
    assert credit_for(Shot(*START, 0, 0, "mapillary/1", author="anna", licence="CC BY-SA 4.0")) == "Photos: anna / Mapillary, CC BY-SA 4.0"
    assert credit_for(Shot(*START, 0, 0, "frame1.jpg", author="Me")) == "Photos: Me"
    assert credit_for(Shot(*START, 0, 0, "12.0/900.0")) == ""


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


# Without a network


def test_folder_uses_natural_order(tmp_path):
    for number in (1, 2, 10):
        cv2.imwrite(str(tmp_path / f"frame{number}.jpg"), np.zeros((9, 16, 3), np.uint8))
    picks, _ = PictureFolder(tmp_path, "Me").plan(None)
    assert [s.source for s in picks] == ["frame1.jpg", "frame2.jpg", "frame10.jpg"]


def test_the_demo_road_changes_along_the_way():
    road = DemoRoad()
    planned, share = road.plan(STRAIGHT)
    assert share == 1 and len({s.scene for s in planned}) == 6
    assert distance_m((planned[-1].lat, planned[-1].lng), END) < 10
    first, last = road.fetch(planned[0]), road.fetch(planned[-1])
    assert first.shape == last.shape == (1300, 1300, 3)
    assert np.abs(first.astype(int) - last.astype(int)).mean() > 5


def test_choosing_a_source():
    assert list(choose_provider(environ={"MAPILLARY_API_TOKEN": "b"}).sources) == ["mapillary", "panoramax"]
    assert list(choose_provider(environ={}).sources) == ["panoramax"]
    assert choose_provider("demo", {}).name == "demo"
    with pytest.raises(ImageryError, match="MAPILLARY_API_TOKEN"):
        choose_provider("mapillary", {})
