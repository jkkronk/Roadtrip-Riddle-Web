"""Players and their scores."""
from datetime import datetime, timezone

from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import func, inspect, text

from quiz.store import ROLLOVER_ZONE

db = SQLAlchemy()


def _now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    google_user_id = db.Column(db.String(100))
    user_name = db.Column(db.String(50))
    scores = db.relationship("GameScore", backref="user", lazy=True, cascade="all, delete-orphan")


class GameScore(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    score = db.Column(db.Integer, nullable=False)
    played_at = db.Column(db.DateTime, nullable=False, default=_now)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    quiz_id = db.Column(db.String(20))  # empty for scores from before quizzes had ids
    on_board = db.Column(db.Boolean, nullable=False, default=True, server_default="1")


def prepare_database():
    """Create the tables, and bring those of an existing installation up to date without losing scores."""
    db.create_all()
    existing = {column["name"] for column in inspect(db.engine).get_columns("game_score")}
    for name, definition in (("quiz_id", "VARCHAR(20)"), ("on_board", "BOOLEAN NOT NULL DEFAULT 1")):
        if name not in existing:
            _run(f"ALTER TABLE game_score ADD COLUMN {name} {definition}")
    # One score per player per quiz, also when two requests arrive at the same moment.
    _run("CREATE UNIQUE INDEX IF NOT EXISTS one_score_per_quiz ON game_score (user_id, quiz_id)")


def _run(statement):
    with db.engine.begin() as connection:
        connection.execute(text(statement))


def daily_board(quiz_id):
    """(name, score) for everybody on today's board, best first."""
    if not quiz_id:
        return []
    return [tuple(row) for row in db.session.query(User.user_name, GameScore.score)
            .join(User, User.id == GameScore.user_id)
            .filter(GameScore.quiz_id == quiz_id, GameScore.on_board.is_(True))
            .order_by(GameScore.score.desc(), GameScore.played_at)]


def monthly_board():
    """(name, total score) for the current calendar month, best first."""
    start = datetime.now(ROLLOVER_ZONE).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    total = func.sum(GameScore.score)
    return [tuple(row) for row in db.session.query(User.user_name, total)
            .join(User, User.id == GameScore.user_id)
            .filter(GameScore.played_at >= start.astimezone(timezone.utc).replace(tzinfo=None))
            .group_by(User.id).order_by(total.desc(), func.min(GameScore.played_at))]


def hide_daily_board(quiz_id):
    """Empty today's board. The scores still count for the month."""
    GameScore.query.filter_by(quiz_id=quiz_id).update({GameScore.on_board: False})
    db.session.commit()
