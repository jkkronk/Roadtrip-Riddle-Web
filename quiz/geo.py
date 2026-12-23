"""Small geography helpers: distances, headings and points along a route."""
import math

import numpy as np

EARTH_RADIUS_M = 6_371_000.0


def distance_m(a, b):
    """Great-circle distance in metres between two (lat, lng) pairs."""
    lat1, lng1, lat2, lng2 = map(math.radians, (*a, *b))
    h = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lng2 - lng1) / 2) ** 2)
    return 2 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(h)))


def bearing(a, b):
    """Compass bearing in degrees (0-360, 0 = north) for travelling from a to b."""
    lat1, lng1, lat2, lng2 = map(math.radians, (*a, *b))
    x = math.sin(lng2 - lng1) * math.cos(lat2)
    y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(lng2 - lng1)
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def offset(point, bearing_deg, metres):
    """The point reached by travelling `metres` from `point` along a bearing."""
    lat1, lng1 = map(math.radians, point)
    theta = math.radians(bearing_deg)
    d = metres / EARTH_RADIUS_M
    lat2 = math.asin(math.sin(lat1) * math.cos(d) + math.cos(lat1) * math.sin(d) * math.cos(theta))
    lng2 = lng1 + math.atan2(math.sin(theta) * math.sin(d) * math.cos(lat1),
                             math.cos(d) - math.sin(lat1) * math.sin(lat2))
    return math.degrees(lat2), (math.degrees(lng2) + 540) % 360 - 180


def angle_diff(a, b):
    """Signed smallest rotation in degrees that takes heading a to heading b."""
    return (b - a + 180) % 360 - 180


class DegenerateRoute(ValueError):
    """Start and end are the same spot, so there is nothing to drive."""


class Route:
    """A polyline that can be asked for the point a given distance along it."""

    def __init__(self, points):
        cleaned = []
        for point in points:
            point = (float(point[0]), float(point[1]))
            if not cleaned or distance_m(cleaned[-1], point) > 0.5:
                cleaned.append(point)
        if len(cleaned) < 2:
            raise DegenerateRoute("A route needs at least two distinct points")
        self.points = cleaned
        steps = [distance_m(a, b) for a, b in zip(cleaned, cleaned[1:])]
        self._cumulative = np.concatenate([[0.0], np.cumsum(steps)])
        self._lat = np.array([p[0] for p in cleaned])
        self._lng = np.array([p[1] for p in cleaned])

    @property
    def length(self):
        return float(self._cumulative[-1])

    def at(self, metres):
        """Point `metres` from the start, clamped to the ends of the route."""
        return (float(np.interp(metres, self._cumulative, self._lat)),
                float(np.interp(metres, self._cumulative, self._lng)))

    def heading_at(self, metres, reach=18.0):
        """
        Direction of travel, measured over a stretch of road around the point.

        Measuring over `reach` metres either side ignores the tiny kinks that map
        polylines have at junctions, which otherwise make the camera twitch.
        """
        behind, ahead = max(0.0, metres - reach * 0.4), min(self.length, metres + reach)
        if ahead - behind < 1.0:
            behind = max(0.0, ahead - reach)
        return bearing(self.at(behind), self.at(ahead))

    def locate(self, point, near=None, window=400.0):
        """
        How far along the route a point is, and how far off it.

        :param near: only look within `window` metres of this distance, so a road
                     that passes the same place twice is not matched to the wrong leg.
        :return: (metres along, metres off)
        """
        lat0 = math.radians(point[0])
        kx, ky = math.cos(lat0) * 111_320.0, 110_540.0
        x, y = (self._lng - point[1]) * kx, (self._lat - point[0]) * ky
        ax, ay, bx, by = x[:-1], y[:-1], x[1:], y[1:]
        dx, dy = bx - ax, by - ay
        t = np.clip(-(ax * dx + ay * dy) / np.maximum(dx * dx + dy * dy, 1e-9), 0, 1)
        off = np.hypot(ax + t * dx, ay + t * dy)
        along = self._cumulative[:-1] + t * np.diff(self._cumulative)
        if near is not None:
            off = np.where(np.abs(along - near) <= window, off, np.inf)
        best = int(np.argmin(off))
        return float(along[best]), float(off[best])

    def tail(self, metres):
        """The last `metres` of the route as a new Route."""
        start = max(0.0, self.length - metres)
        keep = [p for p, d in zip(self.points, self._cumulative) if d > start + 0.5]
        return Route([self.at(start), *keep])


def approach_distances(length, count, cruise_step=42.0, arrive_step=12.0):
    """
    Where along a route to take `count` pictures so that the drive ends at its end.

    Pictures are `cruise_step` metres apart far out and tighten to `arrive_step`
    as the car rolls into the city, so the arrival is slow and detailed. If the
    route is too short every step shrinks by the same factor.
    """
    if count < 2:
        return [length]
    back = np.linspace(0, 1, count - 1)
    steps = arrive_step + (cruise_step - arrive_step) * np.clip(back * 1.5, 0, 1) ** 1.2
    if steps.sum() > length:
        steps *= length / steps.sum()
    from_end = np.concatenate([[0.0], np.cumsum(steps)])
    return [max(0.0, float(length - d)) for d in from_end[::-1]]


def smooth_headings(headings, sigma=1.0):
    """Low-pass a series of compass headings without tripping over the 360/0 wrap."""
    if len(headings) < 3:
        return list(headings)
    unwrapped = np.degrees(np.unwrap(np.radians(headings)))
    radius = max(1, int(round(sigma * 3)))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    padded = np.pad(unwrapped, radius, mode="edge")
    smoothed = np.convolve(padded, kernel / kernel.sum(), mode="valid")
    return [float(h % 360) for h in smoothed]
