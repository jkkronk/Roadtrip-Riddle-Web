"""
Collecting the pictures of a drive.

A *provider* knows where to get street-level pictures. It works in two passes:
`scout` decides which picture to take at each point of the route, using only
free lookups, and `download` fetches the chosen ones. A route with poor coverage
is therefore rejected before any picture has been paid for.
"""
from quiz.imagery.base import ImageryError, Provider, Shot
from quiz.imagery.google import GoogleStreetView
from quiz.imagery.local import DemoRoad, PictureFolder
from quiz.imagery.mapillary import Mapillary

__all__ = ["DemoRoad", "GoogleStreetView", "ImageryError", "Mapillary", "PictureFolder", "Provider",
           "Shot", "choose_provider"]


def choose_provider(name="auto", environ=None):
    """
    Build a provider by name: 'google', 'mapillary', 'demo' or 'auto'.

    'auto' uses whichever service has a key configured, Google first.
    """
    import os
    environ = os.environ if environ is None else environ
    google_key, mapillary_token = environ.get("GOOGLE_API_KEY"), environ.get("MAPILLARY_API_TOKEN")
    if name == "auto":
        name = "google" if google_key else "mapillary" if mapillary_token else None
        if name is None:
            raise ImageryError("Set GOOGLE_API_KEY or MAPILLARY_API_TOKEN to collect street pictures")
    if name == "google":
        if not google_key:
            raise ImageryError("GOOGLE_API_KEY is not set")
        return GoogleStreetView(google_key, quality=environ.get("RR_PICTURE_QUALITY", "high"))
    if name == "mapillary":
        if not mapillary_token:
            raise ImageryError("MAPILLARY_API_TOKEN is not set")
        return Mapillary(mapillary_token)
    if name == "demo":
        return DemoRoad()
    raise ImageryError(f"Unknown picture source '{name}'")
