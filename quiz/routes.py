"""Driving routes into a city, from Google Directions or the public OSRM server."""
import logging
import os

import polyline
import requests

from quiz.destinations import USER_AGENT
from quiz.geo import DegenerateRoute, Route

log = logging.getLogger(__name__)

GOOGLE_DIRECTIONS_URL = "https://maps.googleapis.com/maps/api/directions/json"
OSRM_URL = "https://router.project-osrm.org/route/v1/driving/{};{}"


class RouteError(RuntimeError):
    """The routing service refused the request."""


def google_route(start, end, api_key):
    """A driving route from Google Directions, or None if there is no road between the points."""
    response = requests.get(GOOGLE_DIRECTIONS_URL, timeout=20, params={
        "origin": f"{start[0]:.6f},{start[1]:.6f}",
        "destination": f"{end[0]:.6f},{end[1]:.6f}",
        "mode": "driving",
        "key": api_key,
    })
    response.raise_for_status()
    data = response.json()
    if data["status"] in ("ZERO_RESULTS", "NOT_FOUND"):
        return None
    if data["status"] != "OK":
        raise RouteError(f"Google Directions: {data['status']} {data.get('error_message', '')}".strip())
    # The overview polyline is simplified and cuts corners, which points the camera
    # into buildings. The polylines of the individual steps follow the actual road.
    points = []
    for leg in data["routes"][0]["legs"]:
        for step in leg["steps"]:
            points.extend(polyline.decode(step["polyline"]["points"]))
    return Route(points)


def osrm_route(start, end):
    """A driving route from OpenStreetMap data. Needs no key."""
    coordinates = (f"{lng:.6f},{lat:.6f}" for lat, lng in (start, end))
    response = requests.get(OSRM_URL.format(*coordinates), timeout=20,
                            params={"overview": "full", "geometries": "polyline"},
                            headers={"User-Agent": USER_AGENT})
    if response.status_code == 400:  # NoRoute / NoSegment
        return None
    response.raise_for_status()
    routes = response.json().get("routes")
    return Route(polyline.decode(routes[0]["geometry"])) if routes else None


def find_route(start, end):
    """
    A driving route between two points, or None if they are not connected by road.

    Google is asked first if there is a key. Not every key may use Directions, which
    Google counts as a legacy service, so OpenStreetMap steps in when it refuses.
    """
    api_key = os.environ.get("GOOGLE_API_KEY")
    try:
        if api_key:
            try:
                return google_route(start, end, api_key)
            except RouteError as error:
                log.warning("Using OpenStreetMap for the route instead. %s", error)
        return osrm_route(start, end)
    except DegenerateRoute as error:
        log.info("Skipping route from %s: %s", start, error)
        return None
