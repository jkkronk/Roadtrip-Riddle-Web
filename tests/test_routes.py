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


def test_google_route_follows_every_step(answer):
    steps = [{"polyline": {"points": polyline.encode(leg)}} for leg in ([A, B], [B, C])]
    answer({"status": "OK", "routes": [{"legs": [{"steps": steps}]}]})
    assert routes.google_route(A, C, "key").length == pytest.approx(1000, rel=0.02)


def test_no_road_is_not_an_error(answer):
    answer({"status": "ZERO_RESULTS"})
    assert routes.google_route(A, C, "key") is None


def test_a_refused_key_is(answer):
    answer({"status": "REQUEST_DENIED", "error_message": "no billing"})
    with pytest.raises(routes.RouteError, match="no billing"):
        routes.google_route(A, C, "key")


def test_openstreetmap_steps_in_when_google_refuses(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "key")

    def get(url, **options):
        return Reply({"status": "REQUEST_DENIED"} if "google" in url else {"routes": [{"geometry": polyline.encode([A, B, C])}]})
    monkeypatch.setattr(routes.requests, "get", get)
    assert routes.find_route(A, C).length == pytest.approx(1000, rel=0.02)


def test_osrm_is_used_without_a_key(answer):
    asked = answer({"routes": [{"geometry": polyline.encode([A, B, C])}]})
    assert routes.find_route(A, C).length == pytest.approx(1000, rel=0.02)
    assert "project-osrm" in asked[0][0]


def test_a_route_that_goes_nowhere_is_skipped(answer):
    answer({"routes": [{"geometry": polyline.encode([A, A])}]})
    assert routes.find_route(A, A) is None
