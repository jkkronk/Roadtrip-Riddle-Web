"""
Command line for making quizzes.

    python -m quiz build                      a random city, live at the next 05:00 that is free
    python -m quiz build Lisbon --now         a given city, live right away
    python -m quiz build --demo --now         a drawn demo drive, no API keys needed
    python -m quiz build Oslo --frames DIR    use your own pictures
    python -m quiz redo ID script             write new clues for a draft
    python -m quiz redo ID rest               finish a build that was interrupted
    python -m quiz social ID                  make the vertical cut of a quiz
    python -m quiz list
"""
import argparse
import logging
import sys

from quiz.jobs import JobStatus
from quiz.pipeline import STAGES, Build, BuildError, build_lock, without_secrets
from quiz.store import Store

# What has to be run again after changing something.
REDO = {
    "route": ["route", "pictures", "video"],
    "script": ["script", "voice", "video"],
    "voice": ["voice", "video"],
    "pictures": ["pictures", "video"],
    "video": ["video"],
}


def stages_for(quiz, change):
    """The stages to run for a change, or with 'rest', those that an interrupted build did not get to."""
    missing = [stage for stage, done in (("route", quiz.route or quiz.source == "folder"), ("script", quiz.clues),
                                         ("voice", quiz.duration), ("pictures", quiz.shots), ("video", quiz.ready)) if not done]
    wanted = set(REDO.get(change, ())) | set(missing)
    return [stage for stage in STAGES if stage in wanted]


def parse(arguments=None):
    parser = argparse.ArgumentParser(prog="python -m quiz", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", help="data folder, instead of RR_DATA_PATH")
    parser.add_argument("--job", help=argparse.SUPPRESS)
    parser.add_argument("--title", default="", help=argparse.SUPPRESS)
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build", help="make a new quiz")
    build.add_argument("city", nargs="?", help="leave out for a random city")
    build.add_argument("--source", default="auto", choices=["auto", "google", "mapillary", "demo"])
    build.add_argument("--demo", action="store_const", const="demo", dest="source", help="same as --source demo")
    build.add_argument("--frames", metavar="DIR", help="use the pictures in this folder")
    build.add_argument("--credit", default="", help="who to credit for the pictures in --frames")
    build.add_argument("--voice", default="auto", choices=["auto", "openai", "elevenlabs", "silent"])
    build.add_argument("--social", action="store_true", help="also make the vertical cut")
    when = build.add_mutually_exclusive_group()
    when.add_argument("--now", action="store_const", const="now", dest="publish", help="go live when finished")
    when.add_argument("--draft", action="store_const", const="draft", dest="publish", help="do not publish")
    build.set_defaults(publish="next")

    redo = commands.add_parser("redo", help="run a stage of an existing quiz again")
    redo.add_argument("quiz")
    redo.add_argument("stage", choices=[*REDO, "rest"])
    social = commands.add_parser("social", help="make the vertical cut of a quiz")
    social.add_argument("quiz")
    for command in (redo, social):
        command.add_argument("--voice", default="auto", choices=["auto", "openai", "elevenlabs", "silent"])
    commands.add_parser("list", help="show all quizzes")
    return parser.parse_args(arguments)


def list_quizzes(store):
    current = store.current()
    for quiz in store.all():
        state = "TODAY" if quiz is current else "draft" if not quiz.publish_at else \
            "planned" if quiz in store.scheduled() else "past"
        print(f"{quiz.id}  {state:8} {quiz.date}  {quiz.destination.label}")


def run(options, store):
    if options.command == "list":
        return list_quizzes(store)

    with build_lock(store):
        job = JobStatus(store, options.title or options.command, options.job) if options.job else None
        report = job.report if job else lambda stage, part, message: print(f"[{part:4.0%}] {message}", flush=True)
        build = None
        try:
            if options.command == "build":
                stages = ["route", "script", "voice", "pictures", "video"] + ["social"] * options.social
                build = Build(store, source=options.source, voice=options.voice, folder=options.frames,
                              credit=options.credit, stages=stages, report=report)
                quiz = build.run(options.city)
                build.finish(None if options.publish == "draft" else options.publish)
            else:
                quiz = store.get(options.quiz)
                if quiz is None:
                    raise BuildError(f"There is no quiz '{options.quiz}'")
                stages = ["social"] if options.command == "social" else stages_for(quiz, options.stage)
                if quiz.publish_at and set(stages) - {"video", "social"}:
                    raise BuildError("This quiz is published. Take it down before changing its clues or pictures")
                build = Build(store, quiz, source=quiz.source or "auto", voice=options.voice, stages=stages,
                              report=report, retake=options.command == "redo" and options.stage == "voice")
                quiz = build.run()
        except Exception as error:
            logging.getLogger("quiz").debug("Build failed", exc_info=True)
            if job:
                job.failed(error, build.quiz if build else None)
            raise
        if job:
            job.done(quiz)
        print(f"{quiz.id}: {quiz.destination.label}, {quiz.duration:.0f} s, {len(quiz.shots)} pictures"
              + (f", live from {quiz.publish_at}" if quiz.publish_at else ", draft"))


def main(arguments=None):
    options = parse(arguments)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpcore", "openai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    try:
        run(options, Store(options.data))
    except Exception as error:
        print(f"Failed: {without_secrets(error)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
