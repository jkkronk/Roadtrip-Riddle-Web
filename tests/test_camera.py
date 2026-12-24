from dataclasses import replace

import cv2
import numpy as np
import pytest

from quiz.audio import MediaError
from quiz.camera import Drive, angles, find_bonnet, find_road, rotation, thumbnail
from quiz.geo import Route, offset
from quiz.imagery import DemoRoad, Shot

ROAD = Route([(53.40, -6.26), offset((53.40, -6.26), 180, 5000)])


@pytest.fixture(scope="module")
def road(tmp_path_factory):
    """Two scenes of the drawn road: (shots, folder)."""
    folder = tmp_path_factory.mktemp("road")
    provider = DemoRoad()
    planned, _ = provider.plan(ROAD)
    shots = [shot for shot in planned if shot.scene in (3, 5)]
    shots = [shot for scene in (3, 5) for shot in [s for s in shots if s.scene == scene][:7]]
    return [Shot.from_dict(s.to_dict()) for s in provider.download(shots, folder)], folder


def small(drive, seconds, size=(270, 480)):
    return drive.frame(seconds, size).astype(int)


def test_the_picture_moves_evenly_and_only_jumps_at_the_cut(road):
    shots, folder = road
    drive = Drive(shots, folder, [(0, 2), (2, 4)])
    frames = [small(drive, t) for t in np.arange(0, 4, 0.05)]
    changes = np.array([np.abs(a - b).mean() for a, b in zip(frames, frames[1:])])
    cut = int(np.argmax(changes))
    assert cut == 39
    others = np.delete(changes, cut)
    assert others.max() < 0.6 * changes[cut]
    assert others.min() > 0.05  # it never freezes


def test_between_two_pictures_it_shows_what_a_camera_there_would_see(road):
    """The drawn road can be photographed anywhere, so invented views can be compared with real ones."""
    shots, folder = road
    scene = shots[:7]
    drive = Drive(scene, folder, [(0, 6)])
    drive.lens = {True: 60.0, False: 60.0}
    provider = DemoRoad()
    middle = Shot(0, 0, heading=0, along=0, source=f"{(scene[2].along + scene[3].along) / 2:.1f}/{ROAD.length:.1f}", fov=scene[0].fov)
    provider.download([middle, Shot.from_dict(scene[0].to_dict())], folder)
    truth = Drive([middle], folder, [(0, 1)], creep=0)
    truth.lens = drive.lens
    level = drive._levels[scene[2].file].mean() if scene[2].file in drive._levels else 1
    assert level == pytest.approx(1, abs=0.3)
    size = (270, 480)
    seen, real = drive.frame(0, size, share=2.5 / 6), truth.frame(0.0, size)
    dissolve = cv2.addWeighted(drive.frame(0, size, share=2 / 6), 0.5, drive.frame(0, size, share=3 / 6), 0.5, 0)

    def edges(image):
        return cv2.Laplacian(cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (0, 0), 1.5), cv2.CV_32F)

    def likeness(image):
        return np.corrcoef(edges(image).ravel(), edges(real).ravel())[0, 1]
    assert likeness(seen) > 0.6
    assert likeness(seen) > likeness(dissolve) + 0.1


def test_uneven_exposure_leaves_no_edges(road, tmp_path):
    """One picture is darker. Where it ends and the one before goes on, there must not be a line."""
    shots, folder = road
    for n, shot in enumerate(shots[:5]):
        image = cv2.imread(str(folder / shot.file))
        cv2.imwrite(str(tmp_path / shot.file), cv2.convertScaleAbs(image, alpha=0.7 if n == 2 else 1.0))
    drive, uneven = (Drive(shots[:5], where, [(0, 4)]) for where in (folder, tmp_path))

    def road_ahead(drive, share):
        return drive.frame(0, (270, 480), share=share)[330:470, 60:120].mean(axis=(1, 2))
    for share in (0.3, 0.4, 0.45):
        ratio = road_ahead(uneven, share) / road_ahead(drive, share)
        assert np.abs(np.diff(ratio)).max() < 0.05
        assert np.ptp(ratio) < 0.25


def test_one_picture_is_enough_for_a_scene(road):
    shots, folder = road
    drive = Drive(shots[:1], folder, [(0, 3)])
    assert np.abs(small(drive, 0) - small(drive, 2.9)).mean() > 0.5


def test_the_camera_turns_towards_what_there_is_to_see(road):
    shots, folder = road

    def view(aim):
        drive = Drive([replace(shot, aim=aim) for shot in shots[:4]], folder, [(0, 2)])
        return cv2.cvtColor(drive.frame(0, (270, 480), share=0), cv2.COLOR_BGR2GRAY), drive
    (ahead, drive), (right, _) = view(0), view(8)
    patch = ahead[140:260, 120:200]
    found = cv2.minMaxLoc(cv2.matchTemplate(right, patch, cv2.TM_CCOEFF_NORMED))[3]
    focal = 240 / drive._half_height(drive.scenes[0], (270, 480))
    assert found[0] - 120 == pytest.approx(-focal * np.tan(np.radians(8)), abs=6) and abs(found[1] - 140) < 5
    # But not beyond the edge of the pictures.
    assert 8 < view(80)[1].scenes[0].look[0, 0] < shots[0].fov / 2 - 10


@pytest.mark.parametrize("size", [(1080, 1920), (1280, 720), (300, 300)])
def test_every_shape_of_screen_is_filled(road, size):
    shots, folder = road
    frame = Drive(shots[:4], folder, [(0, 2)]).frame(0.7, size)
    assert frame.shape == (size[1], size[0], 3)


def test_scenes_need_times_and_pictures(road, tmp_path):
    shots, folder = road
    with pytest.raises(ValueError, match="2 scenes"):
        Drive(shots, folder, [(0, 2)])
    with pytest.raises(MediaError, match="missing"):
        Drive(shots[:3], tmp_path, [(0, 2)])


def test_pictures_that_have_nothing_in_common_still_work(tmp_path):
    shots = []
    for n in range(4):
        noise = cv2.resize(np.random.default_rng(n).integers(0, 255, (30, 40, 3), np.uint8), (800, 600))
        cv2.imwrite(str(tmp_path / f"{n}.jpg"), noise)
        shots.append(Shot(0, 0, heading=350 + 7 * n, along=9.0 * n, source=str(n), file=f"{n}.jpg", fov=70))
    drive = Drive(shots, tmp_path, [(0, 2)])
    assert all(np.isfinite(small(drive, t)).all() for t in (0, 0.9, 2))


def test_angles_undo_rotation():
    assert angles(rotation(20, -5, 3)) == pytest.approx((20, -5, 3), abs=1e-6)


def test_the_road_is_found_under_the_camera():
    random = np.random.default_rng(3)
    ahead = random.uniform(4, 30, 300)
    ground = np.stack([random.uniform(-4, 4, 300), 1.6 - 0.02 * ahead + random.normal(0, 0.03, 300), ahead], axis=1)
    houses = np.stack([random.choice([-9, 9], 300), random.uniform(-8, 1.4, 300), random.uniform(4, 40, 300)], axis=1)
    height, slope = find_road([ground, houses])
    for away in (5, 10, 20):
        assert height - slope * away == pytest.approx(1.6 - 0.02 * away, rel=0.1)
    assert find_road([houses[:10]]) is None


def test_the_bonnet_of_the_car_is_noticed():
    def view(seed, bonnet):
        image = cv2.GaussianBlur(np.random.default_rng(seed).integers(60, 200, (900, 1200, 3), np.uint8), (0, 0), 4)
        if bonnet:
            image[800:] = 20
        return thumbnail(image)
    assert find_bonnet([view(n, True) for n in range(8)], 90) == pytest.approx(800 / 900, abs=0.03)
    assert find_bonnet([view(n, False) for n in range(8)], 90) == 1.0
