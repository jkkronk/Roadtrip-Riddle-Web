"""
Running builds in the background.

A build takes minutes, far longer than a web request should. It therefore runs as
`python -m quiz` in a process of its own, which also survives a restart of the web
workers, and reports its progress through a small status file.
"""
import json
import logging
import os
import secrets
import subprocess
import sys
from pathlib import Path

from quiz.pipeline import Busy, is_busy, without_secrets
from quiz.store import utcnow, write_json

log = logging.getLogger(__name__)
PROJECT = Path(__file__).resolve().parent.parent


def _status_file(store):
    return store.root / "job.json"


class JobStatus:
    """Writes the progress of the running build to the status file."""

    def __init__(self, store, title, job_id=None):
        self.file = _status_file(store)
        self.data = {"id": job_id or secrets.token_hex(4), "title": title, "state": "running", "stage": "",
                     "message": "Starting", "progress": 0.0, "quiz": None, "started": utcnow().isoformat()}
        self._write()

    def _write(self, **changes):
        self.data.update(changes, updated=utcnow().isoformat())
        write_json(self.file, self.data)

    def report(self, stage, progress, message):
        if stage != self.data["stage"] or message != self.data["message"] or progress - self.data["progress"] >= 0.005:
            self._write(stage=stage, progress=round(progress, 4), message=message)

    def done(self, quiz):
        self._write(state="done", progress=1.0, message="Finished", quiz=quiz.id)

    def failed(self, error, quiz=None):
        self._write(state="failed", message=without_secrets(error)[:500], quiz=quiz.id if quiz else None)


def status(store):
    """The latest build as a dict, or None if there has not been one."""
    try:
        data = json.loads(_status_file(store).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if data["state"] == "running" and not is_busy(store):
        # The lock is gone, so the process is too. Read again in case it finished a moment ago.
        data = json.loads(_status_file(store).read_text(encoding="utf-8"))
        starting = (utcnow() - utcnow().fromisoformat(data["updated"])).total_seconds() < 20
        if data["state"] == "running" and not starting:
            data.update(state="failed", message="The build was interrupted")
    return data


def start(store, title, *arguments):
    """Start `python -m quiz <arguments>` in the background and return the job's status."""
    if is_busy(store):
        raise Busy("Another quiz is being built right now")
    job = JobStatus(store, title)
    with open(store.root / "job.log", "wb") as output:
        subprocess.Popen(
            [sys.executable, "-m", "quiz", "--data", str(store.root.resolve()), "--job", job.data["id"],
             "--title", title, *arguments],
            cwd=PROJECT, env={**os.environ, "PYTHONUNBUFFERED": "1"}, stdin=subprocess.DEVNULL, stdout=output,
            stderr=subprocess.STDOUT, start_new_session=True)
    return job.data
