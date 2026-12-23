# Roadtrip Riddle

A daily game. A car drives into a mystery city while a host reads five clues, from nearly impossible to nearly
obvious. Name the city before the car gets there.

Play it at https://roadtrip-riddle.onrender.com

<img src="misc/home.png" alt="The home page, a yellow road sign that asks: where are we going?">
<img src="misc/drive.jpg" alt="A round in progress, with the drive, the clues and a number plate to type a guess on">
<img src="misc/score.png" alt="The score page, a green sign with the name of the city and a map of the route">

## Try it without any keys

Needs Python 3.11 or newer. ffmpeg comes with the requirements.

```bash
git clone https://github.com/jkkronk/Roadtrip-Riddle-Web.git
cd Roadtrip-Riddle-Web
pip install -r requirements.txt
python -m quiz build Lisbon --demo --now
gunicorn --timeout 600 server:app
```

This drives a drawn road, without a voice, at http://localhost:8000.

## Settings

All settings are environment variables. For real quizzes you need OpenAI and one source of pictures.

| Variable | What it does |
| --- | --- |
| `OPENAI_API_KEY` | Writes the clues, and reads them out |
| `GOOGLE_API_KEY` | Pictures. The key needs the *Street View Static API*. If it also has the *Directions API*, routes come from Google, and otherwise from OpenStreetMap |
| `MAPILLARY_API_TOKEN` | Pictures from Mapillary, used when there is no Google key |
| `ELEVENLABS_API_KEY` | Uses ElevenLabs for the voice instead of OpenAI |
| `FLASK_USER`, `FLASK_PASSWORD` | Password for the garage. Without them nobody can get in |
| `GOOGLE_OAUTH_KEY`, `GOOGLE_OAUTH_SECRET` | Google sign-in, for the leaderboard. The callback is `/login/authorized` |
| `RR_DATA_PATH` | Where quizzes are kept, `data` by default. Put it on a disk that survives a deploy |
| `SECRET_KEY` | Signs the session cookie. Without it, a key is made and kept in the data folder |
| `DATABASE_URL` | Where scores are kept, `sqlite:///app.db` by default, which is in `instance/` |

Fine-tuning: `OPENAI_MODEL`, `OPENAI_VOICE_MODEL`, `OPENAI_VOICE`, `ELEVENLABS_VOICE_ID`, `ELEVENLABS_MODEL`,
`RR_PICTURE_QUALITY` (`standard` takes one Google picture per spot instead of two, at half the cost) and
`COOKIE_SECURE` (`1` when the site is on https; this is automatic on Render).

## Making quizzes

### In the garage

Open `/admin` to build a quiz, follow its progress, watch the result and plan it for a day. Click pictures that spoil
the drive, such as a lorry or a tunnel wall, to render the video without them.

<img src="misc/garage.jpg" alt="The garage, with the video, the clues and all pictures of a drive">

### On the command line

```bash
python -m quiz build                     # a random city, live at the next free 05:00 in Brussels
python -m quiz build Oslo --draft        # look at it before publishing
python -m quiz build Oslo --frames DIR   # use your own pictures
python -m quiz build --social            # also make a vertical video for social media
python -m quiz redo ID script            # new clues for a draft
python -m quiz redo ID rest              # finish a build that was interrupted
python -m quiz list
```

### Every day by itself

One request builds a quiz in the background and puts it live at the next 05:00:

```bash
curl -u admin_user:password -d publish=next https://your-site/admin/build
```

The addresses of the first version (`/clear_quiz`, `/new_quiz_random`, `/new_frames`, `/new_video`) still work.

## How a quiz is made

1. **Route.** Roads into the city are tried from all directions until one has street pictures nearly all the way. Looking
   for pictures is free, so a city without coverage costs a few route requests at most.
2. **Clues.** The model writes five clues. They are sent back if one names the city.
3. **Voice.** Every take is checked against the script, and recorded again if the voice went off script.
4. **Pictures.** One for every half second, placed so that the drive always ends at a landmark in the city, slower and
   more detailed towards the end. They are kept, so an interrupted build continues where it stopped.
5. **Video.** A virtual camera moves through the pictures, which makes a smooth drive out of stills. The music makes room
   for the voice.

The code for this is in `quiz/`. A quiz is a folder with a `quiz.json` in `<data>/quizzes/`, and today's quiz is simply
the newest one whose time has come.

## Rights to the pictures

The credit that the source asks for is part of the video. Read the
[Street View policies](https://developers.google.com/maps/documentation/streetview/policies) before you publish or keep
videos made from Google's pictures. Mapillary's pictures have an open licence, CC BY-SA.

The font is [Overpass](https://github.com/RedHatOfficial/Overpass), under the SIL Open Font License.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -n auto
```

They use no network and no keys.
