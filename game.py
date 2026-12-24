"""
The rules of a round.

The clock, the wrong guesses and the score live in the signed session, never in
the page, so a player cannot read the answer or make up a score.
"""
import re
import time

from flask import session

WRONG_TURN = 2  # points lost per wrong guess
LAST_CHANCE = 8.0  # seconds after the end of the video in which a guess still counts, for zero points
REMEMBERED_ROUNDS = 30  # what fits comfortably in a cookie

_USERNAME = re.compile(r"^[a-zA-Z0-9_]{1,20}$")


def is_valid_username(username):
    """1 to 20 letters, digits or underscores."""
    return bool(_USERNAME.fullmatch(username or ""))


def calculate_score(elapsed, duration, wrong=0):
    """The share of the drive that was left, in percent, minus wrong turns. A right answer in time is worth at least 1."""
    if duration <= 0 or elapsed >= duration:
        return 0
    left = (duration - max(0.0, elapsed)) / duration * 100
    return max(1, int(left) - WRONG_TURN * wrong)


class Round:
    """One player's attempt at one quiz."""

    def __init__(self, quiz, data):
        self.quiz = quiz
        self.started, self.wrong, self.score, self.ranked = data

    @classmethod
    def of(cls, quiz):
        """The current player's round for a quiz, or None if they have not started."""
        data = session.get("rounds", {}).get(quiz.id) if quiz else None
        return cls(quiz, data) if data else None

    @classmethod
    def start(cls, quiz, ranked):
        """Start the clock. Starting again, for instance by reloading the page, does not reset it."""
        running = cls.of(quiz)
        if running:
            return running
        started = cls(quiz, [round(time.time(), 2), 0, None, int(ranked)])
        started.save()
        return started

    def save(self):
        rounds = dict(session.get("rounds", {}))
        rounds[self.quiz.id] = [self.started, self.wrong, self.score, self.ranked]
        for old in sorted(rounds, key=lambda key: rounds[key][0])[:-REMEMBERED_ROUNDS]:
            del rounds[old]
        session["rounds"] = rounds
        session.permanent = True

    @property
    def elapsed(self):
        return time.time() - self.started

    @property
    def finished(self):
        return self.score is not None

    @property
    def out_of_time(self):
        return self.elapsed > self.quiz.duration + LAST_CHANCE

    def finish(self, solved):
        if not self.finished:
            self.score = calculate_score(self.elapsed, self.quiz.duration, self.wrong) if solved else 0
            self.save()
        return self.score

    def wrong_turn(self):
        self.wrong += 1
        self.save()

    def heard(self):
        """The clues that the host has started reading. The rest stay on the server."""
        now = self.elapsed + 0.8  # so that the text is on screen when the voice starts
        return [{"number": number, "text": clue["text"]} for number, clue in enumerate(self.quiz.clues, 1)
                if self.finished or clue.get("start", 0) <= now]


def finished_scores():
    """{quiz id: score} of every round this browser has finished."""
    return {quiz_id: data[2] for quiz_id, data in session.get("rounds", {}).items() if data[2] is not None}


def driving_record(live):
    """
    The player's own numbers over daily drives.

    :param live: published quizzes, newest first
    """
    ranked = {quiz_id: data[2] for quiz_id, data in session.get("rounds", {}).items() if data[3] and data[2] is not None}
    streak = 0
    for position, quiz in enumerate(live):
        if ranked.get(quiz.id, 0) > 0:
            streak += 1
        elif position or quiz.id in ranked:  # not having played today's yet does not end a streak
            break
    return {"drives": len(ranked), "solved": sum(score > 0 for score in ranked.values()), "streak": streak,
            "best": max(ranked.values(), default=0)}
