// Small things that are used on several pages.

// Countdown to the next city.
const countdowns = document.querySelectorAll("[data-countdown]");
function tick() {
  for (const element of countdowns) {
    const left = Math.max(0, Math.floor((new Date(element.dataset.countdown) - Date.now()) / 1000));
    const parts = [Math.floor(left / 3600), Math.floor(left / 60) % 60, left % 60];
    element.textContent = parts.map((part) => String(part).padStart(2, "0")).join(":");
  }
}
if (countdowns.length) {
  tick();
  setInterval(tick, 1000);
}

// Cookie notice, shown once.
const cookies = document.getElementById("cookies");
if (cookies) {
  try {
    cookies.hidden = localStorage.getItem("cookies-seen") === "1";
  } catch {
    cookies.hidden = false; // storage is blocked, so the notice cannot be remembered
  }
  cookies.querySelector("button").addEventListener("click", () => {
    cookies.hidden = true;
    try {
      localStorage.setItem("cookies-seen", "1");
    } catch { /* nothing to remember it in */ }
  });
}

// Share a result without giving the city away.
const share = document.getElementById("share");
if (share) {
  share.addEventListener("click", async () => {
    const { day, url } = share.dataset;
    const score = Number(share.dataset.score);
    const wrong = Number(share.dataset.wrong);
    const cars = Math.round(score / 10);
    const turns = wrong ? `, ${wrong} wrong turn${wrong > 1 ? "s" : ""}` : "";
    const text = `Roadtrip Riddle, ${day}\n${"🚘".repeat(cars)}${"➖".repeat(10 - cars)}\n` +
      `${score} points${turns}. Try to beat me!\n${url}`;
    const said = document.getElementById("shared");
    if (navigator.share && matchMedia("(pointer: coarse)").matches) {
      try {
        await navigator.share({ text });
      } catch { /* closed the share sheet */ }
      return;
    }
    try {
      await navigator.clipboard.writeText(text);
      said.textContent = "Copied. Paste it anywhere.";
    } catch {
      window.prompt("Copy your result:", text);
    }
  });
}

// Ask before doing something that cannot be undone.
for (const button of document.querySelectorAll("[data-confirm]")) {
  button.addEventListener("click", (event) => {
    if (!window.confirm(button.dataset.confirm)) event.preventDefault();
  });
}
