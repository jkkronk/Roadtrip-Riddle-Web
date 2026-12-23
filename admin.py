"""The garage: where quizzes are built, checked and published. Protected by a password."""
import hmac
import os

from flask import Blueprint, abort, current_app, flash, jsonify, redirect, render_template, request, \
    send_from_directory, url_for
from flask_httpauth import HTTPBasicAuth

from models import daily_board, hide_daily_board
from quiz import jobs
from quiz.destinations import all_destinations
from quiz.imagery import SOURCES
from quiz.pipeline import Build, BuildError, build_lock, drop_pictures, edit_short, without_secrets
from quiz.short import post_text
from quiz.store import QUIZ_ID, utcnow

admin = Blueprint("admin", __name__)
auth = HTTPBasicAuth(realm="Roadtrip Riddle garage")


@auth.verify_password
def verify_password(username, password):
    """Check the password. Without FLASK_USER and FLASK_PASSWORD nobody gets in."""
    user, secret = os.environ.get("FLASK_USER"), os.environ.get("FLASK_PASSWORD")
    if not user or not secret:
        return None
    # Both comparisons always run, and take the same time however much of the guess is right.
    matches = [hmac.compare_digest(a.encode(), b.encode()) for a, b in ((username, user), (password, secret))]
    return username if all(matches) else None


@admin.before_request
@auth.login_required
def guard():
    """
    Require the password everywhere, and refuse requests that another website set off.

    Browsers attach the password by themselves, so without this any page an admin
    visits could start builds. Tools like curl do not send this header.
    """
    if request.headers.get("Sec-Fetch-Site", "none") not in ("none", "same-origin"):
        abort(403)


def store():
    return current_app.extensions["quiz_store"]


def quiz_or_404(quiz_id):
    return store().get(quiz_id) or abort(404)


def back(quiz=None):
    return redirect(url_for("admin.quiz", quiz_id=quiz.id) if quiz else url_for("admin.garage"))


def services():
    """Which outside services are set up, for the overview."""
    env = os.environ.get
    return [("Panoramax", True), ("Mapillary", bool(env("MAPILLARY_API_TOKEN"))),
            ("OpenAI", bool(env("OPENAI_API_KEY"))), ("ElevenLabs", bool(env("ELEVENLABS_API_KEY"))),
            ("Google sign-in", bool(env("GOOGLE_OAUTH_KEY")))]


@admin.route("/admin")
def garage():
    shelf = store()
    live = shelf.live()
    return render_template("admin/garage.html", job=jobs.status(shelf), today=live[0] if live else None, past=live[1:],
                           planned=shelf.scheduled(), drafts=shelf.drafts(), services=services(),
                           cities=[d.label for d in all_destinations()], slot=shelf.next_free_slot())


@admin.route("/admin/job")
def job():
    return jsonify(jobs.status(store()) or {})


@admin.post("/admin/build")
def build():
    city = request.form.get("city", "").strip()[:80]
    publish, source = request.form.get("publish", "draft"), request.form.get("source", "auto")
    if publish not in ("now", "next", "draft") or source not in SOURCES:
        abort(400)
    only = request.form.get("only", "")
    if only not in ("", "short", "game"):
        abort(400)
    arguments = ["build", "--source", source]
    arguments += {"now": ["--now"], "draft": ["--draft"], "next": []}[publish]
    arguments += ["--only", only] if only else []
    # '--' keeps a city that starts with a dash from being read as an option.
    arguments += ["--", city] if city else []
    return _start(f"New quiz: {city or 'random city'}", *arguments)


def _start(title, *arguments, quiz=None):
    try:
        jobs.start(store(), title, *arguments)
    except BuildError as error:
        flash(str(error), "error")
    return back(quiz)


@admin.route("/admin/quiz/<quiz_id>")
def quiz(quiz_id):
    found = quiz_or_404(quiz_id)
    return render_template("admin/quiz.html", quiz=found, job=jobs.status(store()), slot=store().next_free_slot(),
                           now=utcnow(), has_frames=found.file("frames").is_dir(), board=daily_board(found.id),
                           post=post_text(found) if found.short else "")


@admin.post("/admin/quiz/<quiz_id>/<action>")
def act(quiz_id, action):
    found = quiz_or_404(quiz_id)
    try:
        if action in ("publish", "schedule"):
            store().publish(found, store().next_free_slot() if action == "schedule" else None)
            store().remember_city(found.destination.name)
            flash("Live now." if action == "publish" else "Planned.", "success")
        elif action == "unpublish":
            store().unpublish(found)
            flash("Taken down. It is a draft again.", "success")
        elif action == "delete":
            store().delete(found)
            flash(f"{found.destination.name} is deleted.", "success")
            return back()
        elif action == "clear-board":
            hide_daily_board(found.id)
            flash("Today's board is empty again.", "success")
        elif action == "redo":
            return _start(f"{found.destination.name}: {request.form['stage']}", "redo", found.id,
                          request.form["stage"], quiz=found)
        elif action == "edit":
            with build_lock(store()):
                changed = edit_short(found, request.form)
            if changed and found.has_pictures:
                return _start(f"{found.destination.name}: new version of the short", "redo", found.id, "short", quiz=found)
            flash("Saved.", "success")
        elif action == "drop":
            chosen = request.form.getlist("file")
            if not chosen:
                raise BuildError("No pictures selected")
            with build_lock(store()):
                drop_pictures(found, chosen)
            return _start(f"{found.destination.name}: without {len(chosen)} pictures", "redo", found.id, "cut", quiz=found)
        else:
            abort(404)
    except (BuildError, ValueError) as error:
        flash(str(error), "error")
    return back(found)


@admin.route("/admin/media/<quiz_id>/<path:name>")
def media(quiz_id, name):
    """Any file of any quiz, drafts included."""
    if not QUIZ_ID.match(quiz_id):
        abort(404)
    return send_from_directory((store().folder / quiz_id).resolve(), name, conditional=True,
                               as_attachment="download" in request.args)


# The addresses that the first version used, for scheduled jobs that still call them one after another:
# clear_daily_highscore, clear_quiz, new_quiz_random, new_frames, new_video. They wait until the work is done.


def _run_now(quiz, stages, city=None, publish=False):
    build_run = None
    try:
        with build_lock(store()):
            build_run = Build(store(), quiz, source=quiz.source or "auto" if quiz else "auto", stages=stages)
            made = build_run.run(city)
            if publish:
                build_run.finish("now")
        return made, None
    except Exception as error:  # whatever it is, the scheduled job that called this should hear about it
        current_app.logger.warning("Build failed: %s", without_secrets(error))
        return None, (f"Failed: {without_secrets(error)}\n", 500)


def _draft(wanted):
    """The latest draft at a certain point of the build."""
    return next((q for q in store().drafts() if wanted(q)), None)


@admin.route("/clear_daily_highscore")
def clear_daily_highscore():
    current = store().current()
    if current:
        hide_daily_board(current.id)
    return "Daily highscores cleared!"


@admin.route("/clear_quiz")
def clear_quiz():
    """Discard unfinished drafts. The quiz that is live stays up until the next one replaces it."""
    for draft in store().drafts():
        if not draft.ready:
            store().delete(draft)
    return "Quiz cleared!"


@admin.route("/new_quiz_random")
@admin.route("/new_quiz/<city_name>")
def new_quiz(city_name=None):
    made, problem = _run_now(None, ["route", "script", "voice"], city_name)
    return problem or f"Quiz created for {made.destination.name}!"


@admin.route("/new_frames")
def new_frames():
    draft = _draft(lambda q: q.duration and not q.has_pictures)
    if draft is None:
        return "Failed: create a quiz first\n", 409
    _, problem = _run_now(draft, ["pictures"])
    return problem or "Frames created!"


@admin.route("/new_video")
def new_video():
    draft = _draft(lambda q: q.has_pictures and not q.ready)
    if draft is None:
        return "Failed: create frames first\n", 409
    _, problem = _run_now(draft, ["video"], publish=True)
    return problem or "Video created!"
