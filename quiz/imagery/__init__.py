"""
Collecting the pictures of a drive.

A *provider* knows where to get street-level pictures. It works in two passes: `plan` chooses
the pictures along a road, using only searches, and `download` fetches the chosen ones. A road
with poor coverage is therefore rejected before anything else has been done for it.
"""
import os

from quiz.imagery.base import ImageryError, Provider, Shot, credit_for
from quiz.imagery.local import DemoRoad, PictureFolder
from quiz.imagery.open import Mapillary, OpenStreets, Panoramax

__all__ = ["DemoRoad", "ImageryError", "OpenStreets", "PictureFolder", "Provider", "SOURCES", "Shot", "choose_provider",
           "credit_for"]

SOURCES = ("auto", "mapillary", "panoramax", "demo")


def choose_provider(name="auto", environ=None):
    """
    Build a provider by name, see SOURCES.

    'auto' searches Panoramax, which needs no key, and Mapillary if it has one.
    """
    environ = os.environ if environ is None else environ
    token = environ.get("MAPILLARY_API_TOKEN")
    if name == "demo":
        return DemoRoad()
    if name == "mapillary" and not token:
        raise ImageryError("MAPILLARY_API_TOKEN is not set")
    if name in ("auto", "open"):
        return OpenStreets([Mapillary(token), Panoramax()] if token else [Panoramax()])
    if name in ("mapillary", "panoramax"):
        return OpenStreets([Mapillary(token) if name == "mapillary" else Panoramax()])
    raise ImageryError(f"Unknown picture source '{name}'")
