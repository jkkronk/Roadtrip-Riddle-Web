import math

import pytest

from quiz.geo import DegenerateRoute, Route, angle_diff, approach_distances, bearing, distance_m, offset, smooth_headings

HOME = (53.35, -6.26)


def test_distance_between_known_cities():
    assert distance_m((48.8566, 2.3522), (51.5074, -0.1278)) == pytest.approx(343_500, rel=0.01)


@pytest.mark.parametrize("direction", [0, 45, 135, 250, 359])
def test_offset_goes_the_right_way_and_far_enough(direction):
    there = offset(HOME, direction, 9000)
    assert distance_m(HOME, there) == pytest.approx(9000, rel=0.005)
    assert abs(angle_diff(bearing(HOME, there), direction)) < 1


def test_angle_diff_takes_the_short_way_round():
    assert angle_diff(350, 10) == 20
    assert angle_diff(10, 350) == -20


def corner():
    """A kilometre north, then a kilometre east."""
    middle = offset(HOME, 0, 1000)
    return Route([HOME, middle, offset(middle, 90, 1000)])


def test_route_measures_and_finds_places():
    route = corner()
    assert route.length == pytest.approx(2000, rel=0.01)
    assert distance_m(route.at(0), HOME) < 1
    along, off = route.locate(offset(route.at(1500), 0, 12))
    assert along == pytest.approx(1500, abs=5)
    assert off == pytest.approx(12, abs=1.5)
    assert abs(angle_diff(route.heading_at(300), 0)) < 2
    assert abs(angle_diff(route.heading_at(1700), 90)) < 2


def test_tail_keeps_the_end_of_the_route():
    tail = corner().tail(500)
    assert tail.length == pytest.approx(500, rel=0.02)
    assert distance_m(tail.points[-1], corner().points[-1]) < 1


def test_a_route_without_length_is_refused():
    with pytest.raises(DegenerateRoute):
        Route([HOME, HOME])


@pytest.mark.parametrize("length,count", [(2_500, 100), (9_000, 100), (30_000, 130)])
def test_the_drive_always_ends_at_the_destination(length, count):
    """The first version took the first 300 points of the route, and stopped in a field."""
    distances = approach_distances(length, count)
    assert len(distances) == count
    assert distances[-1] == pytest.approx(length)
    assert distances[0] >= 0
    steps = [b - a for a, b in zip(distances, distances[1:])]
    assert min(steps) > 0
    assert steps[-1] < steps[0]  # slows down for the city


def test_smoothing_works_across_north():
    smooth = smooth_headings([358, 2, 358, 2, 358])
    assert all(abs(angle_diff(0, heading)) < 3 for heading in smooth)
    assert not any(math.isnan(heading) for heading in smooth)
