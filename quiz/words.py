"""When each word of a recording is said, worked out from the sound and the text alone."""
import re

import numpy as np

from quiz.audio import RATE

STEP = 0.01  # seconds
_ONES = [1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 3, 1, 2, 2, 2, 2, 3, 2, 2]  # syllables of 'zero' (as said in a year) to 'nineteen'

SMALL_WORDS = set("a an the of to in on at by for from with and or but so as is was are were be been it its you your we our "
                  "they their them his her he she i that this than has had have can do does did will if not".split())
_PAUSE = re.compile(r"[.,:;?!…–—]\W*$")  # a word that people pause after


def spoken_words(text):
    """The words of a text with their punctuation, as they are shown on screen."""
    return [word for word in text.split() if re.search(r"\w", word)]


def _number_syllables(digits):
    if len(digits) == 4 and digits[0] != "0" and digits[1:3] != "00":  # a year: seventeen fifty-five
        return _number_syllables(digits[:2]) + _number_syllables(digits[2:])
    number, total = int(digits), 0
    for size, extra in ((1_000_000, 2), (1000, 2), (100, 2)):
        if number >= size:
            total += _number_syllables(str(number // size)) + extra
            number %= size
    if number >= 20:
        total += 3 if number // 10 == 7 else 2
        number %= 10
        return total + (_ONES[number] if number else 0)
    return total + (_ONES[number] if number or not total else 0)


def syllables(word):
    """Roughly how long it takes to say a word."""
    count = 0
    for part in re.findall(r"\d+|[^\W\d_]+", word.replace(",", "")):
        if part.isdigit():
            count += _number_syllables(part)
        elif len(part) > 1 and part.isupper() and len(part) <= 4:
            count += len(part)  # MGM
        else:
            groups = len(re.findall(r"[aeiouyàáâãäåæèéêëìíîïòóôõöøùúûüœ]+", part.lower()))
            silent = part.lower().endswith("e") and not part.lower().endswith("le") and groups > 1
            count += max(1, groups - silent)
    return max(1, count)


def _weight(word):
    """
    Seconds that a word takes in an average voice.

    The numbers were fitted to a speech synthesiser that reports when it says each word.
    """
    bare = re.sub(r"\W", "", word.lower())
    if bare.isdigit():
        time = 0.1 + 0.17 * syllables(word)
    else:
        time = 0.096 + 0.052 * syllables(word) + 0.04 * len(bare) - (0.118 if bare in SMALL_WORDS else 0)
    return max(0.06, time + (0.1 if _PAUSE.search(word) else 0))


def align(samples, text):
    """
    Estimate the time of every word, as [[word, start, end], ...].

    Pauses in the sound have to fall between two words, most likely where the text has punctuation. Between
    two pauses the words share the time according to their length.
    """
    words = spoken_words(text)
    if not words:
        return []
    window = int(RATE * STEP)
    count = max(1, len(samples) // window)
    loud = np.sqrt(np.mean(samples[:count * window].reshape(count, -1) ** 2, axis=1)) if len(samples) >= window else np.ones(1)
    loud = np.convolve(np.pad(loud, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    speaking = loud > max(1e-4, 0.07 * np.percentile(loud, 95))
    voiced = np.flatnonzero(speaking)
    if len(voiced) < 2:
        speaking[:] = True
        voiced = np.arange(count)
    first, last = voiced[0], voiced[-1] + 1

    # Silences long enough to be a pause rather than the closed lips of a 'p'.
    edges = np.flatnonzero(np.diff(np.concatenate([[1], speaking[first:last].astype(int), [1]])))
    pauses = [(first + a, first + b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= 12]
    # Sound between two pauses that is too short to be a word belongs to a pause.
    pieces, start = [], first
    for a, b in pauses:
        if a - start >= 7:
            pieces.append((start, a))
        start = b
    pieces.append((start, last)) if last - start >= 7 or not pieces else None

    weights = np.array([_weight(word) for word in words])
    before = np.concatenate([[0], np.cumsum(weights)])
    lengths = np.array([b - a for a, b in pieces], float)
    per_weight = lengths.sum() / weights.sum()
    count = len(words)
    stops = np.array([0.0 if _PAUSE.search(w) else 1.0 for w in words])

    # best[k] is the lowest cost of putting the first k words into the pieces so far.
    best, path = np.full(count + 1, np.inf), []
    best[0] = 0
    for number, length in enumerate(lengths):
        fresh, origin = np.full(count + 1, np.inf), np.zeros(count + 1, int)
        gap = pieces[number + 1][0] - pieces[number][1] if number + 1 < len(pieces) else 0
        for k in range(count + 1):
            wanted = (before[k] - before[:k + 1]) * per_weight
            miss = np.abs(wanted - length) / (12 + 0.5 * length)
            cost = best[:k + 1] + miss + np.where(wanted == 0, 0.6 + length / 25, 0)
            if number + 1 < len(pieces) and 0 < k:
                cost = cost + stops[k - 1] * min(1.6, gap / 14)
            origin[k] = int(np.argmin(cost))
            fresh[k] = cost[origin[k]]
        best = fresh
        path.append(origin)
    ends = [count]
    for origin in reversed(path[1:]):
        ends.append(int(origin[ends[-1]]))
    ends = [0, *reversed(ends)]

    result, k = [], 0
    for (a, b), start, end in zip(pieces, ends, ends[1:]):
        if start == end:
            continue
        share = before[start:end + 1] - before[start]
        clock = a + (b - a) * share / share[-1]
        for n in range(start, end):
            result.append([words[n], float(clock[n - start]) * STEP, float(clock[n - start + 1]) * STEP])
    return result
