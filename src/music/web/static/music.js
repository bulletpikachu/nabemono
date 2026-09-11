const base = window.location.pathname.replace(/\/$/, "");
const queueElement = document.querySelector("#queue");
const emptyQueue = document.querySelector("#empty-queue");
const notice = document.querySelector("#notice");
const connection = document.querySelector("#connection");
let state = null;
let renderedAt = performance.now();
let draggedPosition = null;

function formatTime(value) {
  if (value == null || !Number.isFinite(Number(value))) return "—";
  const total = Math.max(0, Math.floor(Number(value)));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const seconds = String(total % 60).padStart(2, "0");
  return hours ? `${hours}:${String(minutes).padStart(2, "0")}:${seconds}` : `${minutes}:${seconds}`;
}

function elapsedNow() {
  if (!state?.current) return 0;
  const elapsed = Number(state.current.elapsed_seconds || 0);
  if (state.current.paused) return elapsed;
  return elapsed + (performance.now() - renderedAt) / 1000;
}

function renderProgress() {
  const current = state?.current;
  const progress = document.querySelector("#progress");
  const elapsed = elapsedNow();
  const duration = Number(current?.duration_seconds || 0);
  progress.max = duration || 1;
  progress.value = Math.min(elapsed, duration || 1);
  document.querySelector("#timing").textContent =
    current ? `${formatTime(elapsed)} / ${formatTime(current.duration_seconds)}` : "0:00";
}

function render(nextState) {
  const queueChanged = !state || state.revision !== nextState.revision;
  state = nextState;
  renderedAt = performance.now();
  const current = state.current;
  document.querySelector("#now-title").textContent = current?.title || "Nothing yet";
  document.querySelector("#now-requester").textContent =
    current?.requested_by ? `Requested by ${current.requested_by}` : "";
  document.querySelector("#pause").disabled = !current || current.paused;
  document.querySelector("#resume").disabled = !current || !current.paused;
  document.querySelector("#skip").disabled = !current;
  document.querySelector("#remaining").textContent =
    `${formatTime(state.remaining_seconds)}${state.remaining_complete ? "" : "+"} remaining`;

  if (queueChanged) {
    queueElement.replaceChildren();
    for (const track of state.queue) {
      const item = document.createElement("li");
      item.className = "queue-item";
      item.draggable = true;
      item.dataset.position = String(track.position);

      const handle = document.createElement("span");
      handle.className = "drag-handle";
      handle.textContent = "⠿";
      handle.title = "Drag to reorder";

      const details = document.createElement("div");
      const title = document.createElement("div");
      title.className = "track-title";
      title.textContent = track.title || "Untitled track";
      const meta = document.createElement("p");
      meta.className = "track-meta muted";
      meta.textContent = `${track.source === "local" ? "Uploaded" : "YouTube"} · ${formatTime(track.duration_seconds)}`;
      details.append(title, meta);

      const remove = document.createElement("button");
      remove.className = "remove";
      remove.type = "button";
      remove.textContent = "Remove";
      remove.addEventListener("click", () => {
        safePost("/api/queue/remove", {position: track.position});
      });

      item.append(handle, details, remove);
      item.addEventListener("dragstart", () => {
        draggedPosition = track.position;
        item.classList.add("dragging");
      });
      item.addEventListener("dragend", () => item.classList.remove("dragging"));
      item.addEventListener("dragover", event => event.preventDefault());
      item.addEventListener("drop", event => {
        event.preventDefault();
        const destination = Number(item.dataset.position);
        if (draggedPosition && draggedPosition !== destination) {
          safePost("/api/queue/move", {source: draggedPosition, destination});
        }
        draggedPosition = null;
      });
      queueElement.append(item);
    }
    emptyQueue.hidden = state.queue.length > 0;
  }
  renderProgress();
}

async function post(path, body) {
  notice.textContent = "";
  const options = {method: "POST"};
  if (body instanceof FormData) {
    options.body = body;
  } else if (body !== undefined) {
    options.headers = {"Content-Type": "application/json"};
    options.body = JSON.stringify(body);
  }
  const response = await fetch(`${base}${path}`, options);
  if (!response.ok) {
    throw new Error((await response.text()) || `Request failed (${response.status})`);
  }
  const payload = await response.json();
  if (payload.status) notice.textContent = payload.status.replaceAll("_", " ");
  return payload;
}

async function safePost(path, body) {
  try {
    return await post(path, body);
  } catch (error) {
    notice.textContent = error.message;
    return null;
  }
}

function run(button, action) {
  button.addEventListener("click", async () => {
    try {
      button.disabled = true;
      await post(`/api/${action}`);
    } catch (error) {
      notice.textContent = error.message;
    }
  });
}

run(document.querySelector("#pause"), "pause");
run(document.querySelector("#resume"), "resume");
run(document.querySelector("#skip"), "skip");

document.querySelector("#youtube-form").addEventListener("submit", async event => {
  event.preventDefault();
  const button = event.currentTarget.querySelector("button");
  try {
    button.disabled = true;
    notice.textContent = "Reading YouTube…";
    const result = await post("/api/play", {url: document.querySelector("#youtube-url").value});
    notice.textContent = `Added ${result.added} track${result.added === 1 ? "" : "s"}.`;
    event.currentTarget.reset();
  } catch (error) {
    notice.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

document.querySelector("#upload-form").addEventListener("submit", async event => {
  event.preventDefault();
  const button = event.currentTarget.querySelector("button");
  try {
    button.disabled = true;
    notice.textContent = "Uploading and checking audio…";
    const data = new FormData(event.currentTarget);
    const result = await post("/api/upload", data);
    notice.textContent = `Added ${result.title}.`;
    event.currentTarget.reset();
  } catch (error) {
    notice.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

const events = new EventSource(`${base}/api/events`);
events.addEventListener("queue", event => {
  connection.textContent = "Live";
  render(JSON.parse(event.data));
});
events.addEventListener("ended", () => {
  connection.textContent = "This session has ended.";
  events.close();
  document.querySelectorAll("button, input").forEach(element => element.disabled = true);
});
events.onerror = () => {
  connection.textContent = "Reconnecting…";
};

setInterval(renderProgress, 500);
