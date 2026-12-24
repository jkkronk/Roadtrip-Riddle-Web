"""Roadtrip Riddle: a daily game in which you guess the city before the car gets there."""
import hashlib
import logging
import os
import secrets
from datetime import timedelta
from functools import lru_cache
from pathlib import Path

from authlib.integrations.base_client import OAuthError
from authlib.integrations.flask_client import OAuth
from flask import Flask, abort, flash, jsonify, redirect, render_template, request, send_from_directory, session, url_for
from requests import RequestException
from sqlalchemy.exc import IntegrityError
from werkzeug.middleware.proxy_fix import ProxyFix

from admin import admin
from game import WRONG_TURN, Round, driving_record, finished_scores, is_valid_username
from models import GameScore, User, daily_board, db, monthly_board, prepare_database
from quiz import destinations
from quiz.geo import distance_m
from quiz.store import ROLLOVER_ZONE, Store, exclusive, next_rollover, utcnow

PUBLIC_FILES = {"quiz.mp4", "poster.jpg", "halftone.png"}

logging.basicConfig(level=logging.INFO)

app = Flask(__name__)
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1)  # the host terminates https in front of us
store = Store()


def secret_key():
    """
    The key that signs sessions, from SECRET_KEY or else kept in the data folder.

    It has to survive restarts and be the same for all workers. Otherwise everyone
    is logged out, and their running round is lost, whenever a worker is replaced.
    """
    if os.environ.get("SECRET_KEY"):
        return os.environ["SECRET_KEY"]
    path = store.root / ".secret_key"
    if not path.exists():
        with open(os.open(path, os.O_CREAT | os.O_WRONLY, 0o600), "w") as file:
            file.write(secrets.token_hex(32))
    return path.read_text()


app.config.update(
    SQLALCHEMY_DATABASE_URI=os.environ.get("DATABASE_URL", "sqlite:///app.db"),
    PERMANENT_SESSION_LIFETIME=timedelta(days=60),
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("COOKIE_SECURE", "1" if os.environ.get("RENDER") else "0") == "1",
    # Refreshing on every request would let a slow response overwrite a newer session.
    SESSION_REFRESH_EACH_REQUEST=False,
    MAX_CONTENT_LENGTH=256 * 1024,
)
app.extensions["quiz_store"] = store
app.register_blueprint(admin)
db.init_app(app)
oauth = OAuth(app)
google = oauth.register(
    "google",
    client_id=os.environ.get("GOOGLE_OAUTH_KEY"),
    client_secret=os.environ.get("GOOGLE_OAUTH_SECRET"),
    server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
    client_kwargs={"scope": "openid"},  # only the account id is used, so ask for nothing else
)

# Several workers start at the same time, and only one of them should do this.
with exclusive(store.root / "startup.lock"), app.app_context():
    app.secret_key = secret_key()
    prepare_database()
    store.import_legacy()


@lru_cache(maxsize=64)
def _fingerprint(path, _modified):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:8]


@app.template_global()
def asset(name):
    """URL of a static file that changes with its content, so browsers can cache it for long."""
    path = Path(app.static_folder) / name
    return url_for("static", filename=name, v=_fingerprint(str(path), path.stat().st_mtime_ns))


@app.template_global()
def media(quiz, name):
    """URL of a published quiz file."""
    return url_for("quiz_file", quiz_id=quiz.id, name=name, v=int(quiz.file(name).stat().st_mtime))


@app.context_processor
def common():
    return {"signed_in": "google_id" in session, "login_enabled": bool(os.environ.get("GOOGLE_OAUTH_KEY"))}


@app.after_request
def protect(response):
    response.headers.setdefault("Content-Security-Policy",
                                "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
                                "frame-ancestors 'none'; base-uri 'none'; form-action 'self' https://accounts.google.com")
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    if "v" in request.args and request.endpoint in ("static", "quiz_file") and response.status_code in (200, 206, 304):
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    return response


def upcoming():
    """When the next destination goes up."""
    planned = store.scheduled()
    return min([next_rollover(), *(q.published for q in planned[:1])])


def live_quiz(quiz_id):
    """A quiz that players may see, or a 404."""
    quiz = store.get(quiz_id)
    if quiz is None or not quiz.publish_at or quiz.published > utcnow() or not quiz.ready:
        abort(404)
    return quiz


def is_today(quiz):
    current = store.current()
    return current is not None and current.id == quiz.id


# Pages


@app.route("/")
def home():
    quiz = store.current()
    return render_template("home.html", quiz=quiz, played=Round.of(quiz), next_at=upcoming())


@app.route("/play")
@app.route("/play/<quiz_id>")
def play(quiz_id=None):
    quiz = live_quiz(quiz_id) if quiz_id else store.current()
    if quiz is None:
        return render_template("closed.html", next_at=upcoming()), 503
    current = Round.of(quiz)
    if current and not current.finished and current.out_of_time:
        current.finish(solved=False)
    if current and current.finished:
        return redirect(url_for("score", quiz_id=quiz.id))
    return render_template("play.html", quiz=quiz, today=is_today(quiz), resuming=current is not None,
                           wrong_turn=WRONG_TURN)


@app.route("/score")
@app.route("/score/<quiz_id>")
def score(quiz_id=None):
    quiz = live_quiz(quiz_id) if quiz_id else store.current()
    current = Round.of(quiz)
    if not current or not current.finished:
        return redirect(url_for("play", quiz_id=quiz_id))
    submitted = None
    if "google_id" in session:
        submitted = GameScore.query.join(User).filter(User.google_user_id == session["google_id"],
                                                      GameScore.quiz_id == quiz.id).first()
    return render_template("score.html", quiz=quiz, round=current, today=is_today(quiz), next_at=upcoming(),
                           board=daily_board(quiz.id), submitted=submitted, sketch=sketch_route(quiz),
                           record=driving_record(store.live()))


@app.route("/high_scores")
def high_scores():
    quiz = store.current()
    return render_template("high_scores.html", daily=daily_board(quiz.id if quiz else None), monthly=monthly_board(),
                           month=utcnow().astimezone(ROLLOVER_ZONE), quiz=quiz)


@app.route("/archive")
def archive():
    return render_template("archive.html", quizzes=store.live(), scores=finished_scores())


@app.route("/info")
def info():
    return render_template("info.html", wrong_turn=WRONG_TURN, cities=len(destinations.all_destinations()))


@app.route("/video")
def video():
    return redirect(url_for("play"), 301)


@app.route("/explanations")
def explanations():
    return redirect(url_for("score", _anchor="clues"))


@app.route("/get_video")
def get_video():
    quiz = store.current() or abort(404)
    return redirect(media(quiz, "quiz.mp4"))


@app.route("/media/<quiz_id>/<name>")
def quiz_file(quiz_id, name):
    if name not in PUBLIC_FILES:
        abort(404)
    return send_from_directory(live_quiz(quiz_id).folder.resolve(), name, conditional=True)


@app.route("/healthz")
def health():
    quiz = store.current()
    return jsonify(ok=quiz is not None, quiz=quiz.id if quiz else None)


@app.errorhandler(404)
def not_found(_error):
    return render_template("error.html", title="Wrong turn", text="There is no road here. The page may have moved, "
                                                                  "or the quiz has been taken down."), 404


@app.errorhandler(500)
def broken_down(_error):
    return render_template("error.html", title="Breakdown", text="Something under the hood gave out. "
                                                                 "Try again in a minute."), 500


def sketch_route(quiz, size=320, margin=26):
    """The way the car came, as an SVG path that fits a square, north up."""
    points = quiz.route[::max(1, len(quiz.route) // 160)] + quiz.route[-1:]
    if len(points) < 3:
        return None
    west, south = min(p[1] for p in points), min(p[0] for p in points)
    flat = [(distance_m((south, west), (south, lng)), distance_m((south, west), (lat, west))) for lat, lng in points]
    width, height = max(x for x, _ in flat), max(y for _, y in flat)
    scale = (size - 2 * margin) / max(width, height, 1)
    left, low = (size - width * scale) / 2, (size + height * scale) / 2
    spots = [(round(left + x * scale, 1), round(low - y * scale, 1)) for x, y in flat]
    return {"path": "M" + "L".join(f"{x} {y}" for x, y in spots), "start": spots[0], "end": spots[-1], "size": size}


# A round, played over these calls


@app.post("/api/rounds/<quiz_id>/start")
def start_round(quiz_id):
    quiz = live_quiz(quiz_id)
    current = Round.start(quiz, ranked=is_today(quiz))
    return jsonify(elapsed=round(current.elapsed, 2), wrong=current.wrong, finished=current.finished)


def _running_round(quiz_id):
    current = Round.of(live_quiz(quiz_id))
    if current is None:
        abort(409)
    return current


def _over(current):
    return jsonify(result="over", score=current.score, next=url_for("score", quiz_id=current.quiz.id))


@app.post("/api/rounds/<quiz_id>/guess")
def guess(quiz_id):
    current = _running_round(quiz_id)
    if not current.finished and current.out_of_time:
        current.finish(solved=False)
    if current.finished:
        return _over(current)
    text = str((request.get_json(silent=True) or {}).get("guess", "")).strip()[:80]
    if not destinations.normalise(text):
        return jsonify(result="empty")
    answer = current.quiz.destination
    if destinations.is_correct(text, answer):
        current.finish(solved=True)
        return jsonify(result="correct", score=current.score, city=answer.name,
                       next=url_for("score", quiz_id=quiz_id))
    current.wrong_turn()
    return jsonify(result="wrong", wrong=current.wrong, warmth=destinations.warmth(text, answer))


@app.post("/api/rounds/<quiz_id>/give-up")
def give_up(quiz_id):
    current = _running_round(quiz_id)
    current.finish(solved=False)
    return _over(current)


@app.get("/api/rounds/<quiz_id>/clues")
def clues(quiz_id):
    response = jsonify(clues=_running_round(quiz_id).heard())
    response.headers["Cache-Control"] = "no-store"
    return response


# Signing in, which is only needed to get on the leaderboard


@app.route("/login")
def login():
    """Send the player to Google, and remember what they came for."""
    if not os.environ.get("GOOGLE_OAUTH_KEY"):
        abort(404)
    session["after_login"] = "delete" if request.args.get("to") == "delete" else "submit"
    if request.args.get("quiz"):
        session["submit_quiz"] = request.args["quiz"][:20]
    return google.authorize_redirect(url_for("authorized", _external=True))


@app.route("/login/authorized")
def authorized():
    """Google sends the player back here."""
    try:
        token = google.authorize_access_token()
    except (OAuthError, RequestException) as error:
        app.logger.warning("Sign-in failed: %s", type(error).__name__)
        flash("Google sign-in did not go through. Please try again.", "error")
        return redirect(url_for("high_scores"))
    session["google_id"] = token["userinfo"]["sub"]
    if session.pop("after_login", "submit") == "delete":
        return redirect(url_for("delete_score"))
    return redirect(url_for("submit_score"))


@app.route("/submit_score")
def submit_score():
    """Put the player's own finished round on the leaderboard."""
    google_id = session.get("google_id")
    if not google_id:
        return redirect(url_for("login"))
    user = User.query.filter_by(google_user_id=google_id).first()
    if user is None:
        return render_template("enter_username.html")

    quiz_id = session.pop("submit_quiz", None)
    quiz = store.get(quiz_id) if quiz_id else store.current()
    current = Round.of(quiz)
    if not current or not current.finished:
        flash("Finish today's drive first, then your score can go on the board.", "error")
        return redirect(url_for("high_scores"))
    if not current.ranked:
        flash("Drives from the archive are for fun and do not count for the leaderboard.", "error")
        return redirect(url_for("high_scores"))
    db.session.add(GameScore(score=current.score, user_id=user.id, quiz_id=quiz.id))
    try:
        db.session.commit()
    except IntegrityError:
        db.session.rollback()
        return redirect(url_for("already_submitted"))
    flash(f"{current.score} points are on the board, {user.user_name}.", "success")
    return redirect(url_for("high_scores"))


@app.post("/submit_username")
def submit_username():
    """Create the player's account. The Google id comes from the sign-in, not from the form."""
    google_id = session.get("google_id")
    if not google_id:
        return redirect(url_for("login"))
    if User.query.filter_by(google_user_id=google_id).first():
        return redirect(url_for("submit_score"))
    username = request.form.get("username", "").strip()
    error = None
    if not is_valid_username(username):
        error = "Use 1 to 20 letters, numbers or underscores."
    elif User.query.filter(db.func.lower(User.user_name) == username.lower()).first():
        error = "Somebody already drives under that name."
    if error:
        return render_template("enter_username.html", error=error, username=username), 400
    db.session.add(User(google_user_id=google_id, user_name=username))
    db.session.commit()
    return redirect(url_for("submit_score"))


@app.route("/already_submitted")
def already_submitted():
    return render_template("already_submitted.html", next_at=upcoming())


@app.route("/login_for_delete")
def login_for_delete():
    return redirect(url_for("login", to="delete"))


@app.route("/delete_score", methods=["GET", "POST"])
def delete_score():
    """Delete the player's account with all scores, after they confirm it."""
    google_id = session.get("google_id")
    if not google_id:
        return redirect(url_for("login", to="delete"))
    user = User.query.filter_by(google_user_id=google_id).first()
    if user is None:
        session.pop("google_id")
        flash("There are no scores under this Google account.", "error")
        return redirect(url_for("high_scores"))
    if request.method == "GET":
        return render_template("delete_account.html", user=user)
    db.session.delete(user)
    db.session.commit()
    session.pop("google_id")
    flash("Your name and all your scores are deleted.", "success")
    return redirect(url_for("high_scores"))


if __name__ == "__main__":
    app.run(debug=False)
