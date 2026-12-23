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
const remove = contact?.querySelector("button");
if (remove) {
  const update = () => {
    const count = contact.querySelectorAll(":checked").length;
    remove.disabled = count === 0;
    remove.textContent = count ? `Remove ${count} and render again` : "Remove and render again";
  };
  contact.addEventListener("change", update);
  update();
}
