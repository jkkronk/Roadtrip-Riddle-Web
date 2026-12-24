"""
Command line for making shorts and quizzes.

    python -m quiz build                      a random city, live at the next 05:00 that is free
    python -m quiz build Lisbon --now         a given city, live right away
    python -m quiz build Lisbon --only short  just the vertical video, not the game on the site
    python -m quiz build --demo --draft       a drawn demo drive, no network or keys needed
    python -m quiz build Oslo --frames DIR    use your own pictures
    python -m quiz lines ID                   what the host says, line by line
    python -m quiz redo ID voice --own-voice DIR   use your own recordings of those lines
    python -m quiz redo ID script             write a new script for a draft
    python -m quiz redo ID rest               finish a build that was interrupted
    python -m quiz list
"""
import argparse
import logging
import sys

from quiz.imagery import SOURCES
from quiz.jobs import JobStatus
from quiz.pipeline import STAGES, Build, BuildError, build_lock, without_secrets
from quiz.store import Store

# What has to be run again after changing something.
REDO = {
    "route": ["route", "pictures", "short", "video"],
    "script": ["script", "voice", "short", "video"],
    "voice": ["voice", "short", "video"],
    "pictures": ["pictures", "short", "video"],
    "cut": ["short", "video"],
    "short": ["short"],
    "video": ["video"],
}
VOICES = ["auto", "openai", "elevenlabs", "silent"]


def stages_for(quiz, change):
    """The stages to run for a change, or with 'rest', those that an interrupted build did not get to."""
    missing = [stage for stage, done in (("route", quiz.shots), ("script", quiz.clues), ("voice", quiz.duration),
                                         ("pictures", quiz.has_pictures), ("short", quiz.has("short.mp4")),
                                         ("video", quiz.ready)) if not done]
    wanted = set(REDO.get(change, ())) | set(missing if change == "rest" or not quiz.publish_at else ())
    if change == "short":
        wanted -= {"voice", "video"}  # the short needs neither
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
    build.add_argument("--source", default="auto", choices=SOURCES)
    build.add_argument("--demo", action="store_const", const="demo", dest="source", help="same as --source demo")
    build.add_argument("--frames", metavar="DIR", help="use the pictures in this folder")
    build.add_argument("--credit", default="", help="who to credit for the pictures in --frames")
    build.add_argument("--only", choices=["short", "game"], help="make just one of the two videos")
    when = build.add_mutually_exclusive_group()
    when.add_argument("--now", action="store_const", const="now", dest="publish", help="go live when finished")
    when.add_argument("--draft", action="store_const", const="draft", dest="publish", help="do not publish")
    build.set_defaults(publish="next")

    redo = commands.add_parser("redo", help="run a stage of an existing quiz again")
    redo.add_argument("quiz")
    redo.add_argument("stage", choices=[*REDO, "rest"])
    for command in (build, redo):
        command.add_argument("--voice", default="auto", choices=VOICES)
        command.add_argument("--own-voice", metavar="DIR", help="folder with your own recordings, see 'lines'")
    lines = commands.add_parser("lines", help="show what the host says, for recording it yourself")
    lines.add_argument("quiz")
    commands.add_parser("list", help="show all quizzes")
    return parser.parse_args(arguments)


def list_quizzes(store):
    current = store.current()
    for quiz in store.all():
        state = "TODAY" if quiz is current else "draft" if not quiz.publish_at else \
            "planned" if quiz in store.scheduled() else "past"
        print(f"{quiz.id}  {state:8} {quiz.date}  {quiz.destination.label}")


def find_quiz(store, quiz_id):
    quiz = store.get(quiz_id)
    if quiz is None:
        raise BuildError(f"There is no quiz '{quiz_id}'")
    return quiz


def show_lines(quiz):
    if not quiz.short:
        raise BuildError("This quiz has no script yet")
    print("Record each line as a file with this name (wav, m4a or mp3) in one folder.\n"
          "The lines for the game are optional.\n")
    for line in Build(None, quiz).lines():
        print(f"{line.name + '.wav':14} {line.text}")


def run(options, store):
    if options.command == "list":
        return list_quizzes(store)
    if options.command == "lines":
        return show_lines(find_quiz(store, options.quiz))

    with build_lock(store):
        job = JobStatus(store, options.title or options.command, options.job) if options.job else None
        report = job.report if job else lambda stage, part, message: print(f"[{part:4.0%}] {message}", flush=True)
        build = None
        try:
            if options.command == "build":
                stages = [s for s in STAGES if s != {"short": "video", "game": "short"}.get(options.only)]
                build = Build(store, source=options.source, voice=options.voice, folder=options.frames,
                              credit=options.credit, stages=stages, report=report, own_voice=options.own_voice)
                quiz = build.run(options.city)
                # Without a video for the site there is nothing to publish there.
                build.finish(None if options.publish == "draft" or options.only == "short" else options.publish)
            else:
                quiz = find_quiz(store, options.quiz)
                stages = stages_for(quiz, options.stage)
                if quiz.publish_at and set(stages) - {"video", "short"}:
                    raise BuildError("This quiz is published. Take it down before changing its clues or pictures")
                build = Build(store, quiz, source=quiz.source or "auto", voice=options.voice, stages=stages, report=report,
                              retake=options.stage == "voice", own_voice=options.own_voice)
                quiz = build.run()
        except Exception as error:
            logging.getLogger("quiz").debug("Build failed", exc_info=True)
            if job:
                job.failed(error, build.quiz if build else None)
            raise
        if job:
            job.done(quiz)
        print(f"{quiz.id}: {quiz.destination.label}, {len(quiz.shots)} pictures"
              + (f", live from {quiz.publish_at}" if quiz.publish_at else ", draft"))
        for name in ("short.mp4", "short-clean.mp4", "cover.jpg", "quiz.mp4"):
            if quiz.has(name):
                print(f"  {quiz.file(name)}")
        for doubt in quiz.short.get("doubts", ()):
            print(f"  Check before posting: {doubt}")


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
