"""What every picture source has in common."""
import hashlib
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass

import cv2
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from quiz.routes import find_route

log = logging.getLogger(__name__)


class ImageryError(RuntimeError):
    """Pictures cannot be collected, and retrying with another route will not help."""


@dataclass
class Shot:
    """One picture of the drive."""
    lat: float
    lng: float
    heading: float
    along: float  # metres from the start of the route
    source: str = ""  # the provider's id for the picture
    fov: float = 90.0  # horizontal field of view of the saved picture
    file: str = ""
    captured: str = ""

    def to_dict(self):
        data = asdict(self)
        data.update(lat=round(self.lat, 6), lng=round(self.lng, 6), heading=round(self.heading, 1),
                    along=round(self.along, 1), fov=round(self.fov, 1))
        return data

    @classmethod
    def from_dict(cls, data):
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


def make_session(workers=8):
    """An HTTP session that reuses connections and backs off on rate limits and server errors."""
    session = requests.Session()
    retry = Retry(total=4, backoff_factor=0.6, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=("GET",), raise_on_status=False)
    session.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=workers))
    return session


def looks_blank(image):
    """True for placeholder tiles and broken pictures, which are one flat colour."""
    return image is None or float(np.asarray(image, dtype=np.float32).std(axis=(0, 1)).max()) < 8.0


class Provider:
    """Base class for picture sources. Subclasses implement `scout` and `fetch`."""
    name = ""
    credit = ""
    workers = 8
    needs_route = True
    find_route = staticmethod(find_route)

    def __init__(self):
        self.session = make_session(self.workers)

    def scout(self, route, distances, look_at=None):
        """
        Choose a picture for each distance along the route, in driving order.

        Points without a usable picture are left out, so the result can be
        shorter than `distances`.
        """
        raise NotImplementedError

    def fetch(self, shot):
        """Get the picture for a shot as a BGR array."""
        raise NotImplementedError

    def file_name(self, shot):
        """A name that is the same whenever the same picture is asked for."""
        key = f"{self.name}|{shot.source}|{shot.heading:.1f}|{shot.fov:.1f}"
        return hashlib.sha1(key.encode()).hexdigest()[:16] + ".jpg"

    def download(self, shots, folder, progress=None, max_failures=0.25):
        """
        Fetch all shots into a folder, in parallel, and return those that worked.

        Pictures already in the folder are not fetched again, so an interrupted
        build picks up where it stopped.
        """
        os.makedirs(folder, exist_ok=True)
        stop = threading.Event()

        def work(shot):
            if stop.is_set():
                return False
            shot.file = self.file_name(shot)
            path = os.path.join(folder, shot.file)
            if os.path.exists(path):
                return True
            image = self.fetch(shot)
            if looks_blank(image):
                return False
            partial = path + ".part.jpg"
            cv2.imwrite(partial, image, [cv2.IMWRITE_JPEG_QUALITY, 92])
            os.replace(partial, path)
            return True

        ok = [False] * len(shots)
        with ThreadPoolExecutor(self.workers) as pool:
            futures = {pool.submit(work, shot): i for i, shot in enumerate(shots)}
            try:
                for done, future in enumerate(as_completed(futures), 1):
                    index = futures[future]
                    try:
                        ok[index] = future.result()
                    except requests.RequestException as error:
                        log.warning("Picture %d failed: %s", index, type(error).__name__)
                    if progress:
                        progress(done, len(shots))
            except BaseException:
                stop.set()
                raise

        kept = [shot for shot, good in zip(shots, ok) if good]
        if len(kept) < 2 or len(kept) < len(shots) * (1 - max_failures):
            raise ImageryError(f"Only {len(kept)} of {len(shots)} pictures could be downloaded")
        return kept
