"""Driving routes into a city, from OpenStreetMap data. The public OSRM server needs no key."""
import logging

import polyline
import requests

from quiz.destinations import USER_AGENT
from quiz.geo import DegenerateRoute, Route

log = logging.getLogger(__name__)

OSRM_URL = "https://router.project-osrm.org/route/v1/driving/{};{}"


def find_route(start, end):
    """A driving route between two points, or None if they are not connected by road."""
    coordinates = (f"{lng:.6f},{lat:.6f}" for lat, lng in (start, end))
    response = requests.get(OSRM_URL.format(*coordinates), timeout=20,
                            params={"overview": "full", "geometries": "polyline"},
                            headers={"User-Agent": USER_AGENT})
    if response.status_code == 400:  # NoRoute / NoSegment
        return None
    response.raise_for_status()
    routes = response.json().get("routes")
    try:
        return Route(polyline.decode(routes[0]["geometry"])) if routes else None
    except DegenerateRoute as error:
        log.info("Skipping route from %s: %s", start, error)
        return None
