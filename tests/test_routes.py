import polyline
import pytest

from quiz import routes
from quiz.geo import offset

A = (53.35, -6.26)
B, C = offset(A, 0, 500), offset(offset(A, 0, 500), 90, 500)


class Reply:
    def __init__(self, data, status=200):
        self.data, self.status_code = data, status

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


@pytest.fixture
def answer(monkeypatch):
    """Answer the next request, and keep what was asked."""
    asked = []

    def prepare(data, status=200):
        def get(url, **options):
            asked.append((url, options))
            return Reply(data, status)
        monkeypatch.setattr(routes.requests, "get", get)
        return asked
    return prepare


def test_no_road_is_not_an_error(answer):
    answer({"code": "NoRoute"}, 400)
    assert routes.find_route(A, C) is None


def test_routes_come_from_openstreetmap(answer):
    asked = answer({"routes": [{"geometry": polyline.encode([A, B, C])}]})
    assert routes.find_route(A, C).length == pytest.approx(1000, rel=0.02)
    assert "project-osrm" in asked[0][0]


def test_a_route_that_goes_nowhere_is_skipped(answer):
    answer({"routes": [{"geometry": polyline.encode([A, A])}]})
    assert routes.find_route(A, A) is None
