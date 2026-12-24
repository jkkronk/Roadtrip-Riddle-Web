// Garage: live progress of the build, and picking pictures to remove.

const job = document.getElementById("job");
if (job) {
  const first = { id: job.dataset.id, state: job.dataset.state };
  let timer;
  const poll = async () => {
    try {
      const response = await fetch(job.dataset.url);
      const now = await response.json();
      if (now.id) {
        // Finished while we were watching: show the result.
        if (now.state !== "running" && (now.id !== first.id || first.state === "running")) {
          location.reload();
          return;
        }
        job.hidden = now.state === "done";
        job.dataset.state = now.state;
        job.querySelector('[data-job="title"]').textContent = now.title;
        job.querySelector('[data-job="message"]').textContent = now.message;
        job.querySelector("progress").value = now.progress;
        if (now.state === "running") first.state = "running";
      }
    } catch { /* the server may be restarting */ }
    timer = setTimeout(poll, job.dataset.state === "running" ? 1000 : 5000);
  };
  timer = setTimeout(poll, 800);
  addEventListener("pagehide", () => clearTimeout(timer));
}

const contact = document.getElementById("contact");
const remove = contact?.querySelector(".contact-head button");
if (remove) {
  const update = () => {
    const count = contact.querySelectorAll(":checked").length;
    remove.disabled = count === 0;
    remove.textContent = count ? `Remove ${count} and make the videos again` : "Remove and make the videos again";
  };
  contact.addEventListener("change", update);
  for (const button of contact.querySelectorAll("[data-scene]")) {
    button.addEventListener("click", () => {
      const boxes = [...button.closest("h3").nextElementSibling.querySelectorAll("input")];
      const all = boxes.every((box) => box.checked);
      for (const box of boxes) box.checked = !all;
      update();
    });
  }
  update();
}

// Texts for the apps, one tap away.
for (const button of document.querySelectorAll("[data-copy]")) {
  const label = button.textContent;
  button.addEventListener("click", async () => {
    const text = document.getElementById(button.dataset.copy);
    try {
      await navigator.clipboard.writeText(text.textContent);
      button.textContent = "Copied";
    } catch {
      getSelection().selectAllChildren(text);
      button.textContent = "Selected, copy it now";
    }
    setTimeout(() => { button.textContent = label; }, 1800);
  });
}
