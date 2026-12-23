// The drive. The server keeps the clock and the answer; this file plays the video,
// shows clues when they are read out, and sends guesses.

const drive = document.getElementById("drive");
const video = document.getElementById("video");
const ready = document.getElementById("ready");
const startButton = document.getElementById("start");
const lane = document.getElementById("lane");
const posts = [...lane.querySelectorAll(".lane__post")];
const form = document.getElementById("guess");
const input = document.getElementById("city");
const submit = form.querySelector("button");
const report = document.getElementById("report");
const worth = document.getElementById("worth");
const clueList = document.getElementById("clues");
const giveUp = document.getElementById("give-up");
const sound = document.getElementById("sound");
const last = document.getElementById("last");

const duration = Number(drive.dataset.duration);
const starts = drive.dataset.starts.split(" ").filter(Boolean).map(Number);
const wrongTurn = Number(drive.dataset.wrongTurn);
const LAST_CHANCE = 6;

let startedAt = 0; // on this computer's clock, corrected with what the server says
let wrong = 0;
let over = false;
let clueRequest = false;
let nextClueTry = 0;
const tried = new Set();

const elapsed = () => performance.now() / 1000 - startedAt;

async function call(path, body) {
  const options = body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  const response = await fetch(drive.dataset.api + path, options);
  if (!response.ok) throw new Error(`The server answered ${response.status}`);
  return response.json();
}

startButton.addEventListener("click", async () => {
  startButton.disabled = true;
  // Playing has to be asked for inside the click, or phones refuse to play sound.
  const resuming = Boolean(drive.dataset.resuming);
  if (resuming) video.muted = true; // silent until the right place is found
  const playing = video.play().catch(() => {});
  let state;
  try {
    const asked = performance.now();
    state = await call("start", {});
    startedAt = (asked + performance.now()) / 2000 - state.elapsed;
  } catch {
    video.pause();
    video.currentTime = 0;
    startButton.disabled = false;
    startButton.textContent = "No connection. Try again";
    return;
  }
  if (state.finished) {
    location.reload();
    return;
  }
  wrong = state.wrong;
  await playing;
  if (resuming) {
    video.currentTime = Math.min(elapsed(), Math.max(0, duration - 0.1));
    video.muted = false;
  }
  ready.hidden = true;
  sound.hidden = false;
  giveUp.hidden = false;
  input.disabled = false;
  submit.disabled = false;
  input.focus({ preventScroll: true });
  requestAnimationFrame(update);
});

function update() {
  if (over) return;
  const now = elapsed();
  const part = Math.min(1, now / duration);
  lane.style.setProperty("--at", `${(part * 100).toFixed(2)}%`);
  worth.textContent = part >= 1 ? 0 : Math.max(1, Math.floor(100 - part * 100) - wrongTurn * wrong);
  starts.forEach((start, index) => posts[index].classList.toggle("passed", now >= start));

  // If the picture stalled while loading, catch up with the clock.
  if (!video.paused && !video.seeking && video.readyState > 2 && now < duration && now - video.currentTime > 1.5) {
    video.currentTime = now;
  }
  const due = starts.filter((start) => start <= now).length;
  if (due > clueList.children.length && !clueRequest && performance.now() > nextClueTry) loadClues();

  if (now >= duration) {
    const left = Math.ceil(duration + LAST_CHANCE - now);
    last.hidden = false;
    last.textContent = left > 0 ? `We are here. Last chance to name it: ${left}` : "Time to get out";
    if (left <= 0) {
      finish();
      return;
    }
  }
  requestAnimationFrame(update);
}

async function loadClues() {
  clueRequest = true;
  try {
    const { clues } = await call("clues");
    for (const clue of clues.slice(clueList.children.length)) {
      const item = document.createElement("li");
      const label = document.createElement("b");
      item.className = "clue";
      label.textContent = `Clue ${clue.number}`;
      item.append(label, clue.text);
      clueList.append(item);
    }
  } catch { /* tried again in a moment */ }
  nextClueTry = performance.now() + 700;
  clueRequest = false;
}

const WARMTH = {
  cold: ["Cold", "Not even on the right part of the map."],
  warm: ["Warm", "Within 3,000 km of here."],
  hot: ["Hot", "Within 800 km of here."],
};

function say(text, warmth) {
  report.replaceChildren();
  if (warmth) {
    const badge = document.createElement("span");
    badge.className = `warmth warmth--${warmth}`;
    badge.textContent = WARMTH[warmth][0];
    report.append(badge);
  }
  report.append(text);
}

input.addEventListener("input", () => form.classList.remove("wrong"));

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const guess = input.value.trim();
  if (!guess || over || submit.disabled) return;
  const key = guess.toLowerCase();
  if (tried.has(key)) {
    say(`You already tried ${guess}.`);
    input.select();
    return;
  }
  submit.disabled = true;
  try {
    const answer = await call("guess", { guess });
    if (answer.result === "correct") {
      arrive(answer);
      return;
    }
    if (answer.result === "over") {
      leave(answer.next);
      return;
    }
    if (answer.result === "wrong") {
      tried.add(key);
      wrong = answer.wrong;
      say(`${guess} is a wrong turn. ${answer.warmth ? WARMTH[answer.warmth][1] : `That cost you ${wrongTurn} points.`}`, answer.warmth);
      form.classList.remove("wrong");
      void form.offsetWidth; // restarts the animation
      form.classList.add("wrong");
      input.value = "";
    }
  } catch {
    say("That guess did not get through. Try again.");
  }
  submit.disabled = false;
  input.focus({ preventScroll: true });
});

function leave(url) {
  over = true;
  location.assign(url);
}

function arrive(answer) {
  over = true;
  video.pause();
  const sign = document.createElement("div");
  sign.className = "arrived";
  sign.setAttribute("role", "status");
  const name = document.createElement("p");
  name.className = "city";
  name.style.setProperty("--fit", Math.min(15, 92 / Math.max(...answer.city.split(" ").map((word) => word.length))));
  name.textContent = answer.city;
  sign.append(name);
  document.body.append(sign);
  setTimeout(() => location.assign(answer.next), 1500);
}

async function finish() {
  if (over) return;
  over = true;
  submit.disabled = true;
  video.pause();
  try {
    location.assign((await call("give-up", {})).next);
  } catch {
    location.reload(); // the server knows whether time is up
  }
}

giveUp.addEventListener("click", finish);

sound.addEventListener("click", () => {
  video.muted = !video.muted;
  sound.setAttribute("aria-pressed", String(video.muted));
  sound.setAttribute("aria-label", video.muted ? "Turn the sound on" : "Mute");
});
