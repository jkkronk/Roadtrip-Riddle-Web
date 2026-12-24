# Roadtrip Riddle

Vertical videos for TikTok, Instagram Reels and YouTube Shorts, and a daily game on the web. A car drives into a mystery
city while a host gives clues. Name the city before the car gets there.

Play it at https://roadtrip-riddle.onrender.com

<img src="misc/short.jpg" alt="Six moments of a short: the hook on a yellow sign, the clues on a green one, the countdown and the answer in front of the Eiffel Tower">

<sup>Street pictures: immergis / Panoramax, Etalab 2.0</sup>

<img src="misc/home.png" alt="The home page, a yellow road sign that asks: where are we going?">

## Try it without any keys

Needs Python 3.11 or newer. ffmpeg comes with the requirements.

```bash
git clone https://github.com/jkkronk/Roadtrip-Riddle-Web.git
cd Roadtrip-Riddle-Web
pip install -r requirements.txt
python -m quiz build Lisbon --demo --now
gunicorn --timeout 600 server:app
```

This drives a drawn road, without a voice. The command prints where the short is, and the game is at
http://localhost:8000.

## Settings

All settings are environment variables. Only OpenAI is needed for real videos.

| Variable | What it does |
| --- | --- |
| `OPENAI_API_KEY` | Writes the script, and reads it out |
| `MAPILLARY_API_TOKEN` | Pictures from [Mapillary](https://www.mapillary.com/dashboard/developers), free. Without it only Panoramax is searched, which needs no key but mainly covers France and its neighbours |
| `ELEVENLABS_API_KEY` | Uses ElevenLabs for the voice, which sounds livelier and times the captions exactly |
| `FLASK_USER`, `FLASK_PASSWORD` | Password for the garage. Without them nobody can get in |
| `GOOGLE_OAUTH_KEY`, `GOOGLE_OAUTH_SECRET` | Google sign-in, for the leaderboard. The callback is `/login/authorized` |
| `RR_DATA_PATH` | Where quizzes are kept, `data` by default. Put it on a disk that survives a deploy |
| `SECRET_KEY` | Signs the session cookie. Without it, a key is made and kept in the data folder |
| `DATABASE_URL` | Where scores are kept, `sqlite:///app.db` by default, which is in `instance/` |

Fine-tuning: `OPENAI_MODEL`, `OPENAI_VOICE_MODEL`, `OPENAI_VOICE`, `ELEVENLABS_VOICE_ID`, `ELEVENLABS_MODEL`,
`RR_USER_AGENT` (how the app introduces itself to Wikipedia, OpenStreetMap and Panoramax; they ask for a name and an
address to write to, and may slow down requests without one) and `COOKIE_SECURE` (`1` when the site is on https; this is automatic on Render).

## Making videos

### In the garage

Open `/admin` to make a short, follow its progress and watch the result. The page of a video has everything for posting:

- the short, the same without music for adding a trending sound in the app, and a cover picture
- title, text, hashtags and credits, with a button to copy them
- the script, with the sentence from Wikipedia that proves each clue. Change a line, and only that line is recorded again
- all pictures. Click the ones that spoil the drive, or the name of a whole scene, to make the videos without them. Look
  out for real road signs that give the city away: nothing checks for those

<img src="misc/garage.jpg" alt="The garage, with the short, the text of the post, the script and all pictures of a drive">

### On the command line

```bash
python -m quiz build                       # a random city, a short and a game, live at the next free 05:00 in Brussels
python -m quiz build Oslo --only short     # just the short
python -m quiz build Oslo --draft          # look at it before publishing
python -m quiz build Oslo --frames DIR     # use your own pictures
python -m quiz redo ID script              # a new script for a draft
python -m quiz redo ID rest                # finish a build that was interrupted
python -m quiz list
```

### With your own voice

`python -m quiz lines ID` lists what the host says. Record the lines on your phone, name the files as listed, put them in
one folder and run `python -m quiz redo ID voice --own-voice DIR`. The captions follow your recording.

### Every day by itself

One request builds a quiz in the background and puts it live at the next 05:00:

```bash
curl -u admin_user:password -d publish=next https://your-site/admin/build
```

The addresses of the first version (`/clear_quiz`, `/new_quiz_random`, `/new_frames`, `/new_video`) still work.

## How a video is made

1. **Road.** Roads into the city are tried from all directions until one has pictures for six scenes, from the outskirts to
   the landmark. A scene is a stretch that one car photographed every few metres on the same day. A few small pictures of
   each are judged first: scenes that are burnt out, blurred by a dirty lens, hidden behind the car's own roof or simply
   dull are swapped for better ones. The last scene is one in which the landmark can really be seen. Searching is free.
2. **Script.** The model gets the Wikipedia article about the city and writes a hook, three clues, a last surprising fact and
   the text of the post, plus five clues for the game. It has to prove every fact with a sentence from the article, and
   somebody who does not know the answer has to get there with the clues. What stays doubtful is shown in the garage.
3. **Voice.** Every line has its own direction. Takes that went off script are recorded again. All lines end up equally loud.
4. **Pictures.** Those of 360 degree cameras are turned down the road, and lens distortion is taken out.
5. **Short.** A virtual camera drives through the pictures: it works out how the car moved from what neighbouring pictures
   have in common, so houses pass by as they would in a film. Signs, captions that follow the voice word by word, a
   countdown and the answer come on top, cut to music that is made for each video, so no app will mute it.
6. **Drive for the site.** The same scenes, lying down and with more time to think.

The code for this is in `quiz/`. A quiz is a folder with a `quiz.json` in `<data>/quizzes/`, and today's quiz is simply
the newest one whose time has come.

## Rights to the pictures

Nothing comes from Google Maps or Street View, whose terms do not allow videos like these. Pictures come from
[Mapillary](https://www.mapillary.com) and [Panoramax](https://panoramax.fr), and routes from
[OpenStreetMap](https://www.openstreetmap.org/copyright). They may be used, also to earn money, as long as you

- name who took the pictures. The video does that in every scene, and the text for the post does it again. Keep both
- let others share the video under the same licence, if it has pictures under CC BY-SA. The text for the post says so

The font is [Overpass](https://github.com/RedHatOfficial/Overpass), under the SIL Open Font License.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -n auto
```

They use no network and no keys.
