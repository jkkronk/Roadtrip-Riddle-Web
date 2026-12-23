"""
Make a vertical sample video for social media.

    python create_sample.py OUT_FOLDER "Lisbon"

This is a shortcut for `python -m quiz --data OUT_FOLDER build "Lisbon" --draft --social`.
"""
import sys

from quiz.__main__ import main

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__.strip())
    sys.exit(main(["--data", sys.argv[1], "build", sys.argv[2], "--draft", "--social"]))
