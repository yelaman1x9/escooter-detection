// Palette must stay in step with PALETTE in app/render.py so the list swatches
// match the boxes drawn on the image.
const PALETTE = ["#2dd4bf", "#fbbf24", "#f472b6", "#818cf8", "#a3e635"];

const el = (id) => document.getElementById(id);
const drop = el("drop");
const fileInput = el("file");
const promptsInput = el("prompts");
const confInput = el("confidence");
const confOut = el("confidence-out");
const statusEl = el("status");
const errorEl = el("error");
const results = el("results");
const output = el("output");
const list = el("list");
const count = el("count");
const rerun = el("rerun");
const filename = el("filename");

let selectedFile = null;
let busy = false;

/* ---------- model status ---------- */

async function pollHealth() {
  try {
    const res = await fetch("/api/health");
    const { status, default_prompts } = await res.json();

    if (!promptsInput.value) {
      promptsInput.placeholder = default_prompts.join(", ");
    }

    statusEl.dataset.state = status;
    statusEl.textContent = {
      ready: "model ready",
      loading: "loading model — first run downloads weights…",
      idle: "model idle",
      error: "model failed to load — see the terminal running the server",
    }[status];

    if (status === "loading" || status === "idle") setTimeout(pollHealth, 1500);
  } catch {
    statusEl.dataset.state = "error";
    statusEl.textContent = "server unreachable";
  }
}

/* ---------- input ---------- */

confInput.addEventListener("input", () => {
  confOut.textContent = Number(confInput.value).toFixed(2);
});

drop.addEventListener("click", () => fileInput.click());
drop.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});

fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) submit(fileInput.files[0]);
});

["dragenter", "dragover"].forEach((type) =>
  drop.addEventListener(type, (e) => {
    e.preventDefault();
    drop.classList.add("is-over");
  })
);

["dragleave", "drop"].forEach((type) =>
  drop.addEventListener(type, () => drop.classList.remove("is-over"))
);

drop.addEventListener("drop", (e) => {
  e.preventDefault();
  const file = [...e.dataTransfer.files].find((f) => f.type.startsWith("image/"));
  if (file) submit(file);
  else showError("That doesn't look like an image file.");
});

document.addEventListener("paste", (e) => {
  const file = [...(e.clipboardData?.files ?? [])].find((f) =>
    f.type.startsWith("image/")
  );
  if (file) submit(file);
});

rerun.addEventListener("click", () => {
  if (selectedFile) submit(selectedFile);
});

/* ---------- detection ---------- */

async function submit(file) {
  if (busy) return;
  selectedFile = file;
  setBusy(true);
  hideError();
  filename.textContent = `${file.name} · detecting…`;

  const body = new FormData();
  body.append("file", file);
  body.append("prompts", promptsInput.value);
  body.append("confidence", confInput.value);

  try {
    const res = await fetch("/api/detect", { method: "POST", body });
    if (!res.ok) {
      const detail = await res.json().catch(() => ({}));
      throw new Error(detail.detail || `request failed (${res.status})`);
    }
    render(await res.json());
    filename.textContent = `${file.name} · drop another to replace`;
  } catch (err) {
    showError(err.message);
    filename.textContent = "JPEG, PNG, WebP · up to 15 MB";
  } finally {
    setBusy(false);
  }
}

function render(data) {
  output.src = data.image;
  results.hidden = false;

  const n = data.detections.length;
  count.textContent = n === 1 ? "1 detection" : `${n} detections`;

  const colourOf = new Map(
    data.prompts.map((p, i) => [p, PALETTE[i % PALETTE.length]])
  );

  list.innerHTML = "";
  if (!n) {
    const li = document.createElement("li");
    li.className = "empty";
    li.style.gridTemplateColumns = "1fr";
    li.textContent = `Nothing above ${Number(data.confidence).toFixed(2)} confidence. Try lowering the threshold or rewording the classes.`;
    list.append(li);
    return;
  }

  for (const det of data.detections) {
    const li = document.createElement("li");

    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.background = colourOf.get(det.label) ?? PALETTE[0];

    const label = document.createElement("span");
    label.textContent = det.label;

    const conf = document.createElement("span");
    conf.className = "conf";
    conf.textContent = `${Math.round(det.confidence * 100)}%`;

    li.append(swatch, label, conf);
    list.append(li);
  }
}

/* ---------- ui plumbing ---------- */

function setBusy(state) {
  busy = state;
  drop.classList.toggle("is-busy", state);
  rerun.disabled = state || !selectedFile;
}

function showError(message) {
  errorEl.textContent = message;
  errorEl.hidden = false;
}

function hideError() {
  errorEl.hidden = true;
}

rerun.disabled = true;
confOut.textContent = Number(confInput.value).toFixed(2);
pollHealth();
