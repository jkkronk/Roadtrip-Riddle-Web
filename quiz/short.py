"""
The vertical video for TikTok, Instagram Reels and YouTube Shorts.

A full-screen drive with a road sign that collects the clues, captions that follow the host word
by word, a countdown, and the answer on a town sign. Everything that has to be read stays clear
of the places where the apps put their own buttons and texts.
"""
import math
import random
import re
from collections import OrderedDict
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw

from quiz import audio, sound
from quiz.audio import RATE
from quiz.camera import smoothstep
from quiz.imagery.base import TITLES
from quiz.render import BLACK, GREEN, RED, WHITE, YELLOW, Sticker, encode, fit, font, in_order, wrap
from quiz.sound import BEAT
from quiz.voice import Line
from quiz.words import SMALL_WORDS

SIZE = 1080, 1920
FPS = 30

# The apps cover about 210 pixels at the top and 320 at the bottom, and on the lower half 120 on the right.
SIGN = 54, 252, 972  # left, top and width of the signs
CAPTIONS = 500, 1240, 800  # middle, middle and largest width
CREDIT = 60, 1500
TOWN_SIGN = 3 * BEAT  # how long the answer is shown in large letters

RULES = ("Three clues. The sooner you know, the more points.", "You get three clues. The first one's worth the most.",
         "Three clues, and the points are running out.")
QUESTIONS = ("So, how many points did you get?", "Be honest. How many points?", "How many points did you get?")

SEGMENTS = ("hook", "rules", "clue-1", "clue-2", "clue-3", "countdown", "answer")
MERGE_ORDER = ("rules", "countdown", "clue-2", "clue-3", "clue-1", "answer")  # segments that can do without a cut


def lines(quiz):
    """Everything the host says in the short, in order."""
    script, pick = quiz.short, random.Random(quiz.id)
    return [
        Line("hook", script["hook"], "hook"), Line("rules", pick.choice(RULES), "rules"),
        *(Line(f"clue-{n}", clue["text"], "clue") for n, clue in enumerate(script["clues"], 1)),
        Line("answer", f"It's {quiz.destination.name}!", "answer"), Line("payoff", script["payoff"], "payoff"),
        Line("question", pick.choice(QUESTIONS), "question"),
    ]


def _beat(seconds):
    """The first beat of the music at or after a moment."""
    return math.ceil(seconds / BEAT - 1e-6) * BEAT


@dataclass
class Timeline:
    """What happens when. Every cut is on a beat of the music."""
    starts: dict  # when each line begins
    cuts: dict  # when each segment begins, see SEGMENTS
    counts: list  # the countdown
    reveal: float
    seconds: float

    @classmethod
    def plan(cls, takes):
        """:param takes: name of the line -> recording"""
        starts, cuts = {"hook": 0.04}, {"hook": 0.0}
        end = starts["hook"] + takes["hook"].seconds
        # Seconds to think after each line. They get their answer quickly, or they swipe on.
        for name, pause in (("rules", 0.05), ("clue-1", 0.15), ("clue-2", 0.7), ("clue-3", 0.7)):
            cuts[name] = _beat(end + pause)
            starts[name] = cuts[name] + 0.08
            end = starts[name] + takes[name].seconds
        cuts["countdown"] = _beat(end + 0.3)
        counts = [cuts["countdown"] + n * 2 * BEAT for n in range(3)]
        reveal = cuts["answer"] = counts[-1] + 2 * BEAT
        starts["answer"] = reveal + 0.1
        starts["payoff"] = starts["answer"] + takes["answer"].seconds + 0.3
        starts["question"] = starts["payoff"] + takes["payoff"].seconds + 0.25
        return cls(starts, cuts, counts, reveal, _beat(starts["question"] + takes["question"].seconds + 0.45))

    def scenes(self, count):
        """Share out the video among a number of scenes: [(start, end), ...]."""
        names = list(SEGMENTS)
        for name in MERGE_ORDER:
            if len(names) > count:
                names.remove(name)
        starts = [self.cuts[name] for name in names]
        return list(zip(starts, [*starts[1:], self.seconds]))


def pick_scenes(shots, most=len(SEGMENTS)):
    """The last scenes of a drive, as many as the video has use for."""
    groups = OrderedDict()
    for shot in shots:
        groups.setdefault(shot.scene, []).append(shot)
    chosen = list(groups.values())[-most:]
    return [shot for group in chosen for shot in group], len(chosen)


def mix(takes, timeline, signs):
    """The sound of the short: (host with music, host alone), as samples."""
    host = np.zeros(int(round(timeline.seconds * RATE)), np.float32)
    for name, take in takes.items():
        start = int(timeline.starts[name] * RATE)
        end = min(len(host), start + len(take.samples))
        host[start:end] += take.samples[:max(0, end - start)]
    clues = [timeline.cuts[f"clue-{n}"] for n in (1, 2, 3)]
    music = sound.music(timeline.seconds, clues, timeline.counts[0], timeline.reveal)
    effects = sound.effects(timeline.seconds, [t for t in timeline.cuts.values() if t], signs, timeline.counts, timeline.reveal)
    duck = (1 - 0.68 * audio.follow(host))[:, None]
    voice = host[:, None] * np.ones(2, np.float32)
    if not np.abs(host).max(initial=0):
        duck[:] = 1
    return voice + 0.34 * music * duck + 0.4 * effects * (0.5 + 0.5 * duck), voice


# What is on screen

def pop(seconds, length=0.26):
    """Size of something that appears: it overshoots a little and settles."""
    x = min(1.0, max(0.0, seconds / length))
    return 1 + 2.2 * (x - 1) ** 3 + 1.2 * (x - 1) ** 2 if x < 1 else 1.0


def panel(width, height, colour, ink, radius=40):
    image = Image.new("RGBA", (width, height))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle([0, 0, width - 1, height - 1], radius, fill=colour)
    draw.rounded_rectangle([11, 11, width - 12, height - 12], radius - 9, outline=ink, width=6)
    return image, draw


def text_sign(text, colour, ink, below="", largest=132, height=430):
    """A sign with one message, as large as it fits, and perhaps a smaller line below it."""
    left, top, width = SIGN
    room = 76 if below else 0
    face, rows, step = fit(text, width - 110, height - 84 - room, largest)
    height = int(max(230, len(rows) * step + 96 + room))
    image, draw = panel(width, height, colour, ink)
    y = (height - room - len(rows) * step) / 2 + step / 2
    for row in rows:
        draw.text((width / 2, y), row, font=face, fill=ink, anchor="mm")
        y += step
    if below:
        draw.text((width / 2, height - 82), below, font=fit(below, width - 120, 60, 50, weight=700)[0], fill=ink, anchor="mm")
    return Sticker(image, (left, top))


def small_sign(text, colour, ink):
    """One line of text, for when there is something to see behind the sign."""
    left, top, width = SIGN
    face = fit(text, width - 110, 100, 84)[0]
    height, width = 132, min(width, int(face.getlength(text)) + 110)
    image, draw = panel(width, height, colour, ink, radius=34)
    draw.text((width / 2, height / 2 + 3), text, font=face, fill=ink, anchor="mm")
    return Sticker(image, (left, top))


class ClueSign:
    """The green sign that fills up with clues, as if they were towns and the points were kilometres."""
    header, row, foot = 96, 96, 30

    def __init__(self, tags, title="Where are we going?"):
        left, top, width = SIGN
        image, draw = panel(width, self.header + self.row * len(tags) + self.foot, GREEN, WHITE)
        draw.text((48, 60), title, font=font(50, 800), fill=WHITE, anchor="lm")
        draw.text((width - 48, 60), "points", font=font(40, 700), fill=YELLOW, anchor="rm")
        draw.line([(40, self.header), (width - 40, self.header)], fill=WHITE, width=4)
        self.hidden, self.rows, self.fresh, self.glow = [], [], [], []
        for n, tag in enumerate(tags):
            points, y = str(len(tags) - n), top + self.header + n * self.row
            self.hidden.append(self._row(f"Clue {n + 1}", points, (left, y), faint=True))
            self.rows.append(self._row(tag, points, (left, y)))
            self.fresh.append(self._row(tag, points, (left, y), ink=BLACK))
            glow = Image.new("RGBA", (width - 44, self.row - 8), (*YELLOW, 255))
            self.glow.append(Sticker(glow, (left + 22, y + 4)))
        self.base = Sticker(image, (left, top))
        blank = image.copy()
        for n in range(len(tags)):
            row = self._picture(f"Clue {n + 1}", str(len(tags) - n), faint=True)
            blank.alpha_composite(row, (0, self.header + n * self.row))
        self.blank = Sticker(blank, (left, top))

    def _row(self, text, points, position, faint=False, ink=WHITE):
        return Sticker(self._picture(text, points, faint, ink), position)

    def _picture(self, text, points, faint=False, ink=WHITE):
        _, _, width = SIGN
        image = Image.new("RGBA", (width, self.row))
        draw = ImageDraw.Draw(image)
        number = YELLOW if ink == WHITE else ink
        ink = (255, 255, 255, 90) if faint else (*ink, 255)
        face = fit(text, width - 240, 80, 72, weight=600 if faint else 900)[0]
        draw.text((48, self.row / 2 + 3), text, font=face, fill=ink, anchor="lm")
        draw.text((width - 60, self.row / 2 + 3), points, font=font(72), fill=(*number, 110 if faint else 255), anchor="rm")
        return image

    def put_on(self, frame, now, moments, scale=(1.0, 1.0)):
        if scale != (1.0, 1.0):
            self.blank.put_on(frame, scale=scale)
            return
        self.base.put_on(frame)
        for n, moment in enumerate(moments):
            age = now - moment
            if age < 0:
                self.hidden[n].put_on(frame)
                continue
            new = 1 - smoothstep((age - 0.5) / 0.4)
            self.glow[n].put_on(frame, new)
            size = (1.0, max(0.05, pop(age))) if age < 0.3 else (1.0, 1.0)
            self.rows[n].put_on(frame, 1 - new)
            self.fresh[n].put_on(frame, new, scale=size)


class Captions:
    """What the host says, a few words at a time, with the word that is being said on yellow."""

    def __init__(self, said, breaks=(), hold=0.35):
        """
        :param said: [(word, start, end), ...] for the whole video
        :param breaks: moments at which no caption may stay on screen
        """
        self.cards = []  # (from, until, [(moment, sticker), ...])
        groups = self._groups(said)
        for number, group in enumerate(groups):
            following = groups[number + 1][0][1] if number + 1 < len(groups) else math.inf
            until = min([following, group[-1][2] + hold, *(b for b in breaks if b > group[-1][1])])
            self.cards.append((group[0][1], until, [(start, self._draw([w for w, _, _ in group], n))
                                                    for n, (_, start, _) in enumerate(group)]))

    @staticmethod
    def _groups(said):
        groups = []
        for item in said:
            last = groups[-1] if groups else None
            if (last is None or re.search(r"[.!?…,:;]\W*$", last[-1][0]) or item[1] - last[-1][2] > 0.4 or len(last) >= 3
                    or sum(len(w) + 1 for w, _, _ in last) + len(item[0]) > 18):
                groups.append([item])
            else:
                last.append(item)
        # 'lost most / of its buildings' reads better than 'lost most of / its buildings', and names stay together.
        for a, b in zip(groups, groups[1:]):
            while len(a) > 1 and len(b) < 4 and (
                    a[-1][0].lower() in SMALL_WORDS or (a[-1][0].istitle() and a[-1][0].isalpha() and b[0][0].istitle())):
                b.insert(0, a.pop())
        return groups

    @staticmethod
    def _draw(words, active):
        words = [w.strip("\"“”").rstrip(".,;:…").upper() for w in words]
        centre, middle, widest = CAPTIONS
        for size in range(104, 48, -4):
            face = font(size, 900)
            rows = wrap(" ".join(words), face, widest)
            if len(rows) <= 2 and max(map(face.getlength, rows)) <= widest:
                break
        step, pad = int(size * 1.22), 40
        image = Image.new("RGBA", (widest + 2 * pad, step * len(rows) + 2 * pad))
        draw = ImageDraw.Draw(image)
        space, number, spots = face.getlength(" "), 0, []
        for r, row in enumerate(rows):
            x, y = image.width / 2 - face.getlength(row) / 2, pad + step * (r + 0.5)
            for word in row.split():
                spots.append((word, x, y, number == active))
                x += face.getlength(word) + space
                number += 1
        for word, x, y, now in spots:
            if now:
                box = [x - size * 0.16, y - size * 0.56, x + face.getlength(word) + size * 0.16, y + size * 0.5]
                draw.rounded_rectangle(box, size * 0.18, fill=YELLOW)
        for word, x, y, now in spots:
            if now:
                draw.text((x, y), word, font=face, fill=BLACK, anchor="lm")
            else:
                draw.text((x, y), word, font=face, fill=WHITE, anchor="lm", stroke_width=max(6, size // 11), stroke_fill=BLACK)
        return Sticker(image, (int(centre - image.width / 2), int(middle - image.height / 2)))

    def put_on(self, frame, now):
        for start, until, cards in self.cards:
            if start <= now < until:
                sticker = [s for moment, s in cards if moment <= now + 1e-6][-1]
                size = 0.82 + 0.18 * pop(now - start, 0.16)
                sticker.put_on(frame, scale=(size, size) if size != 1 else (1.0, 1.0))
                return


def round_sign(text, radius, ring=RED, fill=WHITE, ink=BLACK, centre=(540, 900)):
    image = Image.new("RGBA", (radius * 4, radius * 4))
    draw = ImageDraw.Draw(image)
    draw.ellipse([0, 0, radius * 4 - 1, radius * 4 - 1], fill=WHITE)
    draw.ellipse([10, 10, radius * 4 - 11, radius * 4 - 11], fill=ring)
    inner = int(radius * 0.36)
    draw.ellipse([inner, inner, radius * 4 - inner - 1, radius * 4 - inner - 1], fill=fill)
    draw.text((radius * 2, radius * 2 + radius * 0.12), text, font=font(int(radius * 2.3)), fill=ink, anchor="mm")
    return Sticker(image.resize((radius * 2, radius * 2), Image.LANCZOS), (centre[0] - radius, centre[1] - radius))


class Confetti:
    """Paper in the colours of the signs, thrown when the answer is given."""
    colours = [YELLOW, WHITE, GREEN, RED]

    def __init__(self, count=90, seed=4):
        pick = random.Random(seed)
        self.pieces = [(pick.uniform(-0.1, 1.1) * SIZE[0], pick.uniform(-300, 500), pick.uniform(-240, 240), pick.uniform(500, 1100),
                        pick.uniform(8, 17), pick.uniform(0, 6), pick.uniform(3, 9), pick.choice(self.colours)) for _ in range(count)]

    def put_on(self, frame, age):
        if not 0 <= age < 2.4:
            return
        for x, y, sideways, fall, size, phase, spin, colour in self.pieces:
            cx, cy = x + sideways * age + 24 * math.sin(age * 4 + phase), y - 420 * age + fall * age ** 2
            turn, flat = phase + spin * age, abs(math.cos(phase + spin * 1.3 * age)) * 0.8 + 0.2
            c, s = math.cos(turn), math.sin(turn)
            corners = [(cx + a * size * c - b * size * flat * s, cy + a * size * s + b * size * flat * c)
                       for a, b in ((-1.3, -1), (1.3, -1), (1.3, 1), (-1.3, 1))]
            cv2.fillConvexPoly(frame, np.round(np.array(corners) * 8).astype(np.int32), colour[::-1], cv2.LINE_AA, 3)


def small_print(text, position, size=24):
    """Text with a dark outline that can be read on anything."""
    rows = wrap(text, font(size, 600), 780)
    image = Image.new("RGBA", (800, len(rows) * int(size * 1.3) + 12))
    draw = ImageDraw.Draw(image)
    for n, row in enumerate(rows):
        draw.text((6, 6 + n * size * 1.3), row, font=font(size, 600), fill=(255, 255, 255, 230), stroke_width=2,
                  stroke_fill=(20, 20, 20, 200))
    return Sticker(image, (position[0], position[1] - image.height))


def brand():
    face = font(34, 900)
    text = "ROADTRIP RIDDLE"
    width = int(face.getlength(text)) + 40
    image = Image.new("RGBA", (width, 54))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle([0, 0, width - 1, 53], 14, fill=BLACK)
    draw.text((20, 29), text, font=face, fill=YELLOW, anchor="lm")
    return Sticker(image, (SIGN[0], SIGN[1] - 66))


def rush(frame, strength):
    """Zoom in and blur towards the edges, for the moment of a cut."""
    width, height = frame.shape[1], frame.shape[0]
    layers = []
    for scale in (1 + strength * k for k in (0.4, 0.7, 1.0)):
        matrix = np.float32([[scale, 0, width / 2 * (1 - scale)], [0, scale, height * 0.45 * (1 - scale)]])
        layers.append(cv2.warpAffine(frame, matrix, (width, height), flags=cv2.INTER_LINEAR))
    return cv2.addWeighted(cv2.addWeighted(layers[0], 0.5, layers[1], 0.5, 0), 0.67, layers[2], 0.33, 0)


class Edit:
    """The finished picture at any moment of the short."""

    def __init__(self, drive, quiz, takes, timeline, credits=()):
        """
        :param takes: name of the line -> recording
        :param credits: who took the pictures, one text per scene
        """
        self.drive, self.time = drive, timeline
        script, place = quiz.short, quiz.destination
        tags = [clue["tag"] for clue in script["clues"]]
        self.moments = [timeline.cuts[f"clue-{n}"] for n in range(1, len(tags) + 1)]
        self.hook = text_sign(script["hook"].rstrip("."), YELLOW, BLACK)
        self.sign, self.last = ClueSign(tags), ClueSign(tags, "Last chance!")
        country = place.country if place.country != place.name else ""
        self.town = text_sign(place.name, YELLOW, BLACK, country, largest=230)
        self.name = small_sign(place.label, YELLOW, BLACK)
        self.numbers = [round_sign(str(n), 190) for n in (3, 2, 1)]
        self.scores = [round_sign(str(n), 92, ring=BLACK, fill=YELLOW, centre=(170 + 222 * i, 930))
                       for i, n in enumerate((3, 2, 1, 0))]
        said = [(word, timeline.starts[name] + a, timeline.starts[name] + b) for name, take in takes.items()
                if name != "hook" for word, a, b in take.words]
        self.captions, self.confetti = Captions(said, timeline.cuts.values()), Confetti()
        self.credits = [small_print(text, CREDIT) if text else None for text in credits]
        self.brand = brand()
        self.cut_times = [t for t in timeline.cuts.values() if t]

    @property
    def signs(self):
        """Moments at which a sign flips, for the sound."""
        return [self.time.cuts["rules"], *self.moments, self.time.starts["question"]]

    def _cut_strength(self, now):
        for cut in self.cut_times:
            if -0.1 <= now - cut < 0:
                return 0.10 * (1 + (now - cut) / 0.1)
            if 0 <= now - cut < 0.2:
                return 0.16 * (1 - (now - cut) / 0.2) ** 2
        return 0.0

    def frame(self, now):
        time = self.time
        frame = self.drive.frame(now, SIZE)
        strength = self._cut_strength(now)
        if strength > 0.004:
            frame = rush(frame, strength)
        self.brand.put_on(frame)
        flip = time.cuts["rules"]
        if now < flip:
            # The hook has to be readable in the very first frame, so it does not fly in. It only leaves.
            self.hook.put_on(frame, scale=(1.0, max(0.0, 1 - smoothstep((now - flip + 0.12) / 0.12))) if now > flip - 0.12 else (1.0, 1.0))
        elif now < time.reveal:
            grow = pop(now - flip)
            sign = self.last if now >= time.counts[0] else self.sign
            sign.put_on(frame, now, self.moments, (1.0, max(0.05, grow)) if grow != 1 else (1.0, 1.0))
        else:
            age = now - time.reveal
            self.confetti.put_on(frame, age)
            if age < TOWN_SIGN:
                size, height = pop(age, 0.34), 1 - smoothstep((age - TOWN_SIGN + 0.12) / 0.12)
                self.town.put_on(frame, scale=(size, size * height) if size * height != 1 else (1.0, 1.0))
            else:
                # The view of the city is the reward, so the sign gets out of the way.
                grow = pop(age - TOWN_SIGN, 0.2)
                self.name.put_on(frame, scale=(1.0, max(0.05, grow)) if grow != 1 else (1.0, 1.0))
            asked = now - time.starts["question"]
            for n, score in enumerate(self.scores):
                size = pop(asked - n * 0.09)
                if asked > n * 0.09:
                    score.put_on(frame, scale=(size, size) if size != 1 else (1.0, 1.0))
        for number, count in enumerate(time.counts):
            if 0 <= now - count < 2 * BEAT:
                size = pop(now - count, 0.2)
                self.numbers[number].put_on(frame, scale=(size, size) if size != 1 else (1.0, 1.0))
        self.captions.put_on(frame, now)
        credit = self.credits[self.drive.scenes.index(self.drive.scene_at(now))] if self.credits else None
        if credit:
            credit.put_on(frame)
        flash = 1 - (now - time.reveal) / 0.3
        if 0 < flash <= 1:
            frame = cv2.addWeighted(frame, 1 - 0.9 * flash ** 2, np.full_like(frame, 255), 0.9 * flash ** 2, 0)
        return frame


def render(drive, quiz, takes, timeline, credits=(), progress=None):
    """Render `short.mp4`, the same without music as `short-clean.mp4`, and `cover.jpg` into the quiz folder."""
    edit = Edit(drive, quiz, takes, timeline, credits)
    folder = quiz.file("audio")
    folder.mkdir(exist_ok=True)
    full, clean = folder / "short.wav", folder / "short-clean.wav"
    with_music, voice = mix(takes, timeline, edit.signs)
    audio.master(with_music, full)
    audio.master(voice, clean)
    total = int(round(timeline.seconds * FPS))

    def draw(number):
        if progress and number % FPS == 0:
            progress(number, total)
        return edit.frame(number / FPS)

    cv2.imwrite(str(quiz.file("cover.jpg")), edit.frame(0.0), [cv2.IMWRITE_JPEG_QUALITY, 90])
    encode(in_order(draw, total), full, quiz.file("short.mp4"), SIZE, FPS, crf=21, max_rate="10M", preset="fast", sound_rate="192k")
    partial = quiz.file("short-clean.part.mp4")
    audio.run_ffmpeg("-i", quiz.file("short.mp4"), "-i", clean, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
                     "-b:a", "192k", "-ar", 48000, "-movflags", "+faststart", partial)
    partial.replace(quiz.file("short-clean.mp4"))


def post_text(quiz):
    """What to paste under the video, with the credits that the licences of the pictures ask for."""
    script = quiz.short
    parts = [script["caption"], " ".join(f"#{re.sub(r'[^0-9A-Za-z_]', '', tag)}" for tag in script["hashtags"])]
    people = OrderedDict()
    for shot in quiz.shots:
        collection = TITLES.get(shot.get("source", "").partition("/")[0])
        if collection:
            names = people.setdefault(f"{collection}, {shot['licence']}", [])
            if (shot["author"] or "contributors") not in names:
                names.append(shot["author"] or "contributors")
    if people:
        credits = "; ".join(f"{', '.join(names)} ({source})" for source, names in people.items())
        # The licence of the pictures also holds for what is made with them.
        shared = " This video may be shared under CC BY-SA 4.0." if any("BY-SA" in source for source in people) else ""
        parts.append(f"Photos: {credits}. Route: OpenStreetMap contributors.{shared}")
    elif quiz.credit:
        parts.append(f"Photos: {quiz.credit}")
    return "\n\n".join(parts)
