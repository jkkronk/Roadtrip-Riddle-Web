"""
From a photo as the camera saved it to a plain picture that looks down the road.

Contributors use everything from phones to 360 degree cameras. After this step all of them are
ordinary pictures without lens distortion, of which the angle of view is known.
"""
import math

import cv2
import numpy as np

VIEW = 100.0  # degrees that are cut out of a 360 degree picture, in both directions
WIDEST = 105.0


def look(yaw, size, fov):
    """Directions of all pixels of a view: x to the right, y down, z ahead, turned `yaw` degrees to the right."""
    width, height = size
    side = math.tan(math.radians(fov / 2))
    x, y = np.meshgrid(np.linspace(-side, side, width, dtype=np.float32),
                       np.linspace(-side * height / width, side * height / width, height, dtype=np.float32))
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return x * c + s, y, c - x * s


def rotation_from(vector):
    """Mapillary's rotation (world to camera, with x to the east, y to the north and z up) as a matrix."""
    return cv2.Rodrigues(np.asarray(vector, np.float64))[0]


def facing(vector):
    """The compass direction in which a camera with this rotation looks."""
    east, north, _ = rotation_from(vector).T @ (0, 0, 1)
    return math.degrees(math.atan2(east, north)) % 360


def from_sphere(image, heading, compass, rotation=None, fov=VIEW):
    """
    The part of a 360 degree picture that can be seen in one direction.

    :param heading: compass direction to look in
    :param compass: compass direction of the middle of the picture
    :param rotation: how the camera was held, which makes the horizon level
    """
    height, width = image.shape[:2]
    across = 2 * width / 360 * math.degrees(math.tan(math.radians(fov / 2)))  # as sharp as the original, not sharper
    size = int(min(2048, across * 1.05)) // 2 * 2
    if rotation is not None:
        x, y, z = look(heading, (size, size), fov)  # z is north, x is east
        x, y, z = np.moveaxis(np.stack([x, z, -y], axis=-1) @ rotation_from(rotation).T.astype(np.float32), -1, 0)
    else:
        x, y, z = look(heading - compass, (size, size), fov)
    u = (np.arctan2(x, z) / (2 * math.pi) + 0.5) * width - 0.5
    v = (np.arctan2(y, np.hypot(x, z)) / math.pi + 0.5) * height - 0.5
    # A bit more on the right, so that there is no line where the picture's ends meet.
    image = cv2.copyMakeBorder(image, 0, 0, 2, 2, cv2.BORDER_WRAP)
    return cv2.remap(image, (u + 2).astype(np.float32), v.astype(np.float32), cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REPLICATE)


def _bend(radius, k1, k2, fisheye):
    """Distance from the middle at which a lens shows something that a perfect lens shows at `radius`."""
    if fisheye:
        angle = np.arctan(radius)
        return angle * (1 + angle ** 2 * (k1 + k2 * angle ** 2))
    return radius * (1 + radius ** 2 * (k1 + k2 * radius ** 2))


def angle_of_view(width, height, focal, k1=0.0, k2=0.0, fisheye=False):
    """Degrees from left to right that are left of a picture after `straighten`."""
    def edge(half):
        """The widest direction that is still inside the picture on this side."""
        radii = np.linspace(0, math.tan(math.radians(WIDEST / 2)), 800)
        seen = _bend(radii, k1, k2, fisheye) * focal * max(width, height)
        turns = np.flatnonzero(np.diff(seen) <= 0)  # beyond this the formula folds back
        last = turns[0] if len(turns) else len(radii) - 1
        return float(np.interp(half, seen[:last + 1], radii[:last + 1]))

    return 2 * math.degrees(math.atan(min(edge(width / 2), edge(height / 2) * width / height)))


def straighten(image, focal, k1=0.0, k2=0.0, fisheye=False):
    """
    Take out the distortion of a lens. `angle_of_view` tells how much of the picture is left.

    :param focal: focal length as a share of the picture's longest side
    """
    height, width = image.shape[:2]
    shrink = min(1.0, 2200 / min(width, height), 2800 / max(width, height))
    size = round(width * shrink), round(height * shrink)
    if abs(k1) + abs(k2) < 1e-4 and not fisheye:
        return cv2.resize(image, size, interpolation=cv2.INTER_AREA) if shrink < 1 else image
    x, y, _ = look(0, size, angle_of_view(width, height, focal, k1, k2, fisheye))
    radius = np.hypot(x, y)
    factor = np.where(radius > 1e-6, _bend(radius, k1, k2, fisheye) / np.maximum(radius, 1e-6), 1.0) \
        * focal * max(width, height)
    return cv2.remap(image, (x * factor + width / 2 - 0.5).astype(np.float32),
                     (y * factor + height / 2 - 0.5).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
