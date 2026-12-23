"""The vertical cut for Reels, Shorts and TikTok, with captions and the answer at the end."""
import cv2
import numpy as np
from PIL import Image, ImageDraw

from quiz.render import Sticker, credit_sticker, encode, font, smoothstep

SIZE = 1080, 1920
YELLOW, BLACK, WHITE, GREEN = (255, 205, 0), (20, 20, 20), (255, 255, 255), (0, 104, 71)

# The apps cover the top and bottom of the screen with their own buttons, so nothing important goes there.
WINDOW = 60, 470, 960, 720
ROAD = 60, 1226, 960, 52
CARD = 60, 1314, 960, 372


def wrap(text, face, width):
    lines = [""]
    for word in text.split():
        longer = f"{lines[-1]} {word}".strip()
        if face.getlength(longer) <= width or not lines[-1]:
            lines[-1] = longer
        else:
            lines.append(word)
    return lines


def fit(text, width, height, largest, smallest=26, weight=800, leading=1.16):
    """The largest type in which a text fits a box."""
    for size in range(largest, smallest, -2):
        face = font(size, weight)
        lines = wrap(text, face, width)
        if len(lines) * size * leading <= height and max(map(face.getlength, lines)) <= width:
            break
    return face, lines, size * leading


def card(label, text, colour=BLACK, largest=60, aside=""):
    """A road sign panel with a small label and as large a text as fits."""
    _, _, width, height = CARD
    image = Image.new("RGBA", (width, height))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle([0, 0, width - 1, height - 1], 44, fill=colour)
    draw.rounded_rectangle([12, 12, width - 13, height - 13], 34, outline=WHITE, width=5)
    draw.text((52, 44), label, font=font(34, 900), fill=YELLOW)
    if aside:
        draw.text((width - 52, 44), aside, font=font(34, 900), fill=YELLOW, anchor="ra")
    face, lines, step = fit(text, width - 104, height - 150, largest)
    y = 104 + (height - 150 - len(lines) * step) / 2
    for line in lines:
        draw.text((52, y), line, font=face, fill=WHITE)
        y += step
    return Sticker(image, CARD[:2])


def backdrop(top, bottom, colour, ink):
    """The full-screen sign that everything else sits on."""
    image = Image.new("RGB", SIZE, colour)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle([22, 22, SIZE[0] - 23, SIZE[1] - 23], 64, outline=ink, width=8)
    for line, y in ((top, 152), (bottom, 296)):
        size = 160
        while font(size).getlength(line) > 960:
            size -= 4
        draw.text((60, y + 72), line, font=font(size), fill=ink, anchor="lm")
    x, y, w, h = WINDOW
    draw.rounded_rectangle([x - 8, y - 8, x + w + 7, y + h + 7], 40, fill=ink)
    draw.text((SIZE[0] / 2, 1748), "ROADTRIP RIDDLE", font=font(40), fill=ink, anchor="mm")
    return np.asarray(image)[..., ::-1].copy()


def _corners(base, radius=32):
    """Four small pieces of the background that round off the corners of the video window."""
    base = Image.fromarray(base[..., ::-1])
    x, y, w, h = WINDOW
    mask = Image.new("L", (radius * 8, radius * 8), 255)
    ImageDraw.Draw(mask).ellipse([0, 0, radius * 8 - 1, radius * 8 - 1], fill=0)
    mask = mask.resize((radius * 2, radius * 2), Image.LANCZOS)
    for right in (0, 1):
        for low in (0, 1):
            left, top = x + right * (w - radius), y + low * (h - radius)
            piece = base.crop((left, top, left + radius, top + radius)).convert("RGBA")
            piece.putalpha(mask.crop((right * radius, low * radius, (right + 1) * radius, (low + 1) * radius)))
            yield Sticker(piece, (left, top))


def _road(draw_on, progress, posts, seconds):
    """A strip of road that fills up with yellow markings as the drive goes on."""
    x, y, w, h = ROAD
    cv2.rectangle(draw_on, (x, y), (x + w, y + h), BLACK[::-1], -1)
    done = x + int(w * progress)
    for start in range(x + 18, x + w - 30, 48):
        colour = YELLOW if start < done else (96, 96, 96)
        cv2.rectangle(draw_on, (start, y + h // 2 - 4), (start + 28, y + h // 2 + 4), colour[::-1], -1)
    for post in posts:
        cx = x + int(w * post)
        cv2.circle(draw_on, (cx, y + h // 2), 13, (WHITE if post <= progress else (96, 96, 96))[::-1], -1, cv2.LINE_AA)
    bob = int(round(np.sin(seconds * 9)))
    cx = min(x + w - 34, max(x + 34, done))
    cv2.rectangle(draw_on, (cx - 30, y + 10 + bob), (cx + 30, y + h - 10 + bob), YELLOW[::-1], -1)
    cv2.rectangle(draw_on, (cx + 4, y + 16 + bob), (cx + 16, y + h - 16 + bob), BLACK[::-1], -1)


def render_social(drive, audio, output, clues, marks, reveal_at, destination, credit="", fps=30, progress=None):
    """
    :param clues: the spoken clue texts
    :param marks: (start, end) seconds per clue
    :param reveal_at: when the host starts to give the answer
    """
    total = int(round(drive.duration * fps))
    asking = backdrop("WHERE ARE", "WE GOING?", YELLOW, BLACK)
    arrived = backdrop("WE HAVE", "ARRIVED", GREEN, WHITE)
    cards = [card(f"CLUE {i}", text.rstrip(" ."), aside=f"{i} / {len(clues)}") for i, text in enumerate(clues, 1)]
    opening = card("ROAD TRIP RIDDLE TIME", "Name the city before we get there")
    countdown = [card("LAST CHANCE", str(n), largest=200) for n in (1, 2, 3)]
    answer = card(destination.country.upper() if destination.country != destination.name else "THE ANSWER IS",
                  destination.name, GREEN, largest=170)
    label = credit_sticker(credit, WINDOW[2:], size=20) if credit else None
    corners = {id(base): list(_corners(base)) for base in (asking, arrived)}
    posts = [start / reveal_at for start, _ in marks]

    # What the card says, and since when.
    scenes = [(0.0, opening), *((start, sign) for (start, _), sign in zip(marks, cards))]
    quiet = marks[-1][1] + 0.4
    seconds_left = min(3, int(reveal_at - quiet))
    scenes += [(reveal_at - n, countdown[n - 1]) for n in range(seconds_left, 0, -1)] + [(reveal_at + 0.9, answer)]

    def frames():
        x, y, w, h = WINDOW
        for number in range(total):
            now = number / fps
            base = arrived if now >= reveal_at + 0.9 else asking
            frame = base.copy()
            view = drive.frame(now, (w, h))
            if label:
                label.put_on(view)
            frame[y:y + h, x:x + w] = view
            for corner in corners[id(base)]:
                corner.put_on(frame)
            _road(frame, min(1.0, now / reveal_at), posts, now)
            current = max(i for i, (since, _) in enumerate(scenes) if since <= now)
            enter = smoothstep((now - scenes[current][0]) / 0.35)
            if enter < 1 and current and base is asking:
                scenes[current - 1][1].put_on(frame)
            scenes[current][1].put_on(frame, enter, dy=int((1 - enter) * 46))
            if progress and number % fps == 0:
                progress(number, total)
            yield frame

    encode(frames(), audio, output, SIZE, fps, crf=23, max_rate="6M")
