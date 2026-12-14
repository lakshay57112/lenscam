/* LensCam front end.
 *
 * Every frame: COCO-SSD finds objects, BlazeFace finds faces, and our own emotion CNN
 * (trained with TensorFlow/Keras, exported for TensorFlow.js) reads each face.
 * All of that runs in the browser. Clicking a box crops it and sends only that crop
 * to the server, where three CrewAI agents run the Lens search.
 * On a static host with no server, the Lens answers from the on-device detector instead.
 */
"use strict";

const $ = (id) => document.getElementById(id);
const video = $("video");
const overlay = $("overlay");
const ctx = overlay.getContext("2d");

const EMOTION_COLORS = {
  angry: "#f87171", disgust: "#a3e635", fear: "#c084fc", happy: "#facc15",
  neutral: "#94a3b8", sad: "#60a5fa", surprise: "#fb923c", contempt: "#f472b6",
};
const OBJECT_COLOR = "#22d3ee";
const FACE_MIN_SCORE = 0.8;
const SMOOTHING = 0.6; // share of the previous frame kept, so labels don't flicker

const state = {
  running: false, paused: false, busy: false, lensBusy: false,
  objectsOn: true, emotionsOn: true,
  coco: null, face: null, emotion: null, labels: [], inputSize: 48,
  objects: [], faces: [], hover: null, frameTimes: [],
};

/* ---------- models ---------- */

function setPill(name, status, text) {
  const el = $(`pill-${name}`);
  el.className = `pill ${status}`;
  el.textContent = text || status;
}

async function loadEmotionModel() {
  setPill("emotion", "loading");
  try {
    const meta = await fetch("models/emotion/labels.json").then((r) => {
      if (!r.ok) throw new Error("no labels");
      return r.json();
    });
    const model = await tf.loadLayersModel("models/emotion/model.json");
    state.labels = meta.labels;
    state.inputSize = meta.input_size || 48;
    tf.tidy(() => model.predict(tf.zeros([1, state.inputSize, state.inputSize, 1])));
    state.emotion = model;
    setPill("emotion", "ready");
    if (meta.test_accuracy) {
      $("emotionInfo").textContent =
        `trained on ${meta.dataset || "FER-2013"}, ${Math.round(meta.test_accuracy * 100)}% test accuracy`;
    }
  } catch (err) {
    setPill("emotion", "missing", "not found");
    console.warn("Emotion model not loaded", err);
  }
}

async function loadModels() {
  await tf.ready();
  setPill("coco", "loading");
  setPill("face", "loading");
  await Promise.allSettled([
    cocoSsd.load({ base: "mobilenet_v2" }) // more accurate than lite_mobilenet_v2, a little slower
      .then((m) => { state.coco = m; setPill("coco", "ready"); })
      .catch((e) => { setPill("coco", "error"); console.error(e); }),
    blazeface.load({ maxFaces: 5 })
      .then((m) => { state.face = m; setPill("face", "ready"); })
      .catch((e) => { setPill("face", "error"); console.error(e); }),
    loadEmotionModel(),
  ]);
}

/* ---------- camera and loop ---------- */

async function startCamera() {
  $("btnStart").disabled = true;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }, audio: false,
    });
    video.srcObject = stream;
    await video.play();
    overlay.width = video.videoWidth;
    overlay.height = video.videoHeight;
    $("stageMsg").hidden = true;
    $("btnPause").disabled = false;
    $("btnLensFrame").disabled = false;
    state.running = true;
    requestAnimationFrame(loop);
  } catch (err) {
    $("btnStart").disabled = false;
    $("stageMsg").querySelector("p").textContent =
      "The camera is blocked or missing. Allow camera access, or upload a photo below.";
  }
}

async function loop() {
  if (!state.running) return;
  if (!state.paused && !state.busy && video.readyState >= 2) {
    state.busy = true;
    try {
      await detect(video);
      countFrame();
    } catch (err) {
      console.error(err);
    } finally {
      state.busy = false;
    }
  }
  draw();
  requestAnimationFrame(loop);
}

function countFrame() {
  const now = performance.now();
  state.frameTimes.push(now);
  while (state.frameTimes.length && now - state.frameTimes[0] > 1000) state.frameTimes.shift();
  $("fps").textContent = `${state.frameTimes.length} fps`;
}

async function detect(source) {
  const jobs = [];
  if (state.objectsOn && state.coco) {
    jobs.push(state.coco.detect(source, 15, 0.5).then((r) => { state.objects = r; }));
  } else {
    state.objects = [];
  }
  if (state.emotionsOn && state.face) {
    jobs.push(detectEmotions(source).then((r) => { state.faces = r; }));
  } else {
    state.faces = [];
  }
  await Promise.all(jobs);
}

/* ---------- emotions ---------- */

function squareBox(x1, y1, x2, y2, width, height, grow = 0.15, center = null) {
  const size = Math.max(x2 - x1, y2 - y1) * (1 + grow);
  const cx = center ? center[0] : (x1 + x2) / 2;
  const cy = center ? center[1] : (y1 + y2) / 2;
  const x = Math.max(0, cx - size / 2);
  const y = Math.max(0, cy - size / 2);
  return { x, y, w: Math.min(size, width - x), h: Math.min(size, height - y) };
}

async function detectEmotions(source) {
  const width = source.videoWidth || source.naturalWidth || source.width;
  const height = source.videoHeight || source.naturalHeight || source.height;
  const found = await state.face.estimateFaces(source, false);
  const boxes = found
    .filter((f) => (Array.isArray(f.probability) ? f.probability[0] : f.probability) >= FACE_MIN_SCORE)
    // BlazeFace's box sits high (forehead to mouth, chin cut off). FER-2013 faces are centred
    // with the chin in frame, so centre the crop on the nose landmark instead.
    .map((f) => squareBox(f.topLeft[0], f.topLeft[1], f.bottomRight[0], f.bottomRight[1], width, height,
      0.15, f.landmarks && f.landmarks[2]))
    .filter((b) => b.w > 8 && b.h > 8);
  if (!boxes.length || !state.emotion) return boxes.map((b) => ({ ...b, probs: null }));

  const n = state.inputSize;
  const probs = tf.tidy(() => {
    const rgb = tf.browser.fromPixels(source).toFloat();
    // Same grayscale formula as Pillow's "L" mode, which the training data used.
    const gray = rgb.mul(tf.tensor1d([0.299, 0.587, 0.114])).sum(2).expandDims(2).expandDims(0);
    const regions = boxes.map((b) => [b.y / height, b.x / width, (b.y + b.h) / height, (b.x + b.w) / width]);
    // Crop at 4x size, then average 4x4 blocks down to n x n: a clean downscale, like the
    // training faces had, instead of one bilinear jump that skips most of the pixels.
    const big = tf.image.cropAndResize(gray, tf.tensor2d(regions), tf.zeros([boxes.length], "int32"), [n * 4, n * 4]);
    const crops = tf.avgPool(big, 4, 4, "valid").div(255);
    // Read each face and its mirror image and average the two (training used flips too).
    const both = state.emotion.predict(tf.concat([crops, tf.reverse(crops, 2)]));
    const [plain, mirrored] = tf.split(both, 2);
    return plain.add(mirrored).div(2);
  });
  const values = await probs.array();
  probs.dispose();
  return smoothFaces(boxes.map((b, i) => ({ ...b, probs: values[i] })));
}

function smoothFaces(faces) {
  const previous = state.faces || [];
  return faces.map((f) => {
    const cx = f.x + f.w / 2;
    const cy = f.y + f.h / 2;
    let best = null;
    let bestDist = Infinity;
    for (const p of previous) {
      if (!p.probs) continue;
      const d = Math.hypot(p.x + p.w / 2 - cx, p.y + p.h / 2 - cy);
      if (d < bestDist) { best = p; bestDist = d; }
    }
    if (best && bestDist < f.w * 0.5 && f.probs) {
      f.probs = f.probs.map((v, i) => SMOOTHING * best.probs[i] + (1 - SMOOTHING) * v);
    }
    return f;
  });
}

function topEmotion(probs) {
  let i = 0;
  probs.forEach((v, j) => { if (v > probs[i]) i = j; });
  return { label: state.labels[i], score: probs[i] };
}

function renderEmotionBars() {
  const el = $("emotionBars");
  const main = state.faces.filter((f) => f.probs).sort((a, b) => b.w * b.h - a.w * a.h)[0];
  if (!main) {
    if (!el.dataset.empty) {
      el.replaceChildren(Object.assign(document.createElement("p"), {
        className: "muted",
        textContent: state.emotion ? "No face in view." : "Emotion model not loaded.",
      }));
      el.dataset.empty = "1";
    }
    return;
  }
  delete el.dataset.empty;
  if (el.children.length !== state.labels.length) {
    el.replaceChildren(...state.labels.map((label) => {
      const row = document.createElement("div");
      row.className = "row";
      row.innerHTML = '<span></span><div class="track"><div class="fill"></div></div><span></span>';
      row.children[0].textContent = label;
      row.querySelector(".fill").style.background = EMOTION_COLORS[label] || OBJECT_COLOR;
      return row;
    }));
  }
  main.probs.forEach((v, i) => {
    const row = el.children[i];
    row.querySelector(".fill").style.width = `${(v * 100).toFixed(0)}%`;
    row.children[2].textContent = `${Math.round(v * 100)}%`;
  });
}

/* ---------- drawing ---------- */

function label(text, x, y, color) {
  const size = Math.max(12, Math.round(overlay.width / 40));
  ctx.font = `600 ${size}px system-ui, sans-serif`;
  const w = ctx.measureText(text).width + 10;
  const top = y - size - 6 < 0 ? y : y - size - 6;
  ctx.fillStyle = color;
  ctx.fillRect(x, top, w, size + 6);
  ctx.fillStyle = "#0b1016";
  ctx.fillText(text, x + 5, top + size);
}

function draw() {
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  const line = Math.max(2, overlay.width / 300);
  for (const o of state.objects) {
    const [x, y, w, h] = o.bbox;
    const hovered = state.hover === o;
    ctx.lineWidth = hovered ? line * 2 : line;
    ctx.strokeStyle = OBJECT_COLOR;
    ctx.strokeRect(x, y, w, h);
    label(`${o.class} ${Math.round(o.score * 100)}%${hovered && o.class !== "person" ? "  · click to Lens" : ""}`,
      x, y, OBJECT_COLOR);
  }
  for (const f of state.faces) {
    const top = f.probs ? topEmotion(f.probs) : null;
    const color = top ? EMOTION_COLORS[top.label] || "#fff" : "#fff";
    ctx.lineWidth = line;
    ctx.strokeStyle = color;
    ctx.strokeRect(f.x, f.y, f.w, f.h);
    const size = Math.max(12, Math.round(overlay.width / 40));
    if (top) label(`${top.label} ${Math.round(top.score * 100)}%`, f.x, f.y + f.h + size + 6, color); // under the box
  }
  renderEmotionBars();
}

/* ---------- clicking a box ---------- */

function videoPoint(event) {
  // The canvas is scaled with object-fit: contain, so undo the letterboxing.
  const rect = overlay.getBoundingClientRect();
  const scale = Math.min(rect.width / overlay.width, rect.height / overlay.height);
  const offX = (rect.width - overlay.width * scale) / 2;
  const offY = (rect.height - overlay.height * scale) / 2;
  return { x: (event.clientX - rect.left - offX) / scale, y: (event.clientY - rect.top - offY) / scale };
}

function objectAt(p) {
  const hits = state.objects.filter(({ bbox: [x, y, w, h] }) => p.x >= x && p.x <= x + w && p.y >= y && p.y <= y + h);
  return hits.sort((a, b) => a.bbox[2] * a.bbox[3] - b.bbox[2] * b.bbox[3])[0] || null; // smallest box wins
}

function faceAt(p) {
  return state.faces.find((f) => p.x >= f.x && p.x <= f.x + f.w && p.y >= f.y && p.y <= f.y + f.h) || null;
}

function cropFrame(x, y, w, h) {
  const pad = 0.08;
  const x0 = Math.max(0, x - w * pad);
  const y0 = Math.max(0, y - h * pad);
  const x1 = Math.min(video.videoWidth, x + w * (1 + pad));
  const y1 = Math.min(video.videoHeight, y + h * (1 + pad));
  const c = document.createElement("canvas");
  c.width = Math.round(x1 - x0);
  c.height = Math.round(y1 - y0);
  c.getContext("2d").drawImage(video, x0, y0, x1 - x0, y1 - y0, 0, 0, c.width, c.height);
  return c;
}

function canvasBlob(canvas) {
  return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.9));
}

overlay.addEventListener("mousemove", (e) => {
  state.hover = objectAt(videoPoint(e));
});
overlay.addEventListener("mouseleave", () => { state.hover = null; });

overlay.addEventListener("click", async (e) => {
  const p = videoPoint(e);
  const obj = objectAt(p);
  if ((obj && obj.class === "person") || (!obj && faceAt(p))) {
    showPrivacy();
    return;
  }
  if (!obj) return;
  const [x, y, w, h] = obj.bbox;
  const crop = cropFrame(x, y, w, h);
  await sendLens(await canvasBlob(crop), obj.class, obj.score, crop.toDataURL("image/jpeg", 0.8));
});

/* ---------- Lens requests ---------- */

function show(which) {
  for (const id of ["lensEmpty", "lensLoading", "lensError", "lensCard"]) $(id).hidden = id !== which;
}

function showPrivacy() {
  renderCard({
    privacy_blocked: true,
    result: { name: "Person", category: "person", summary: "LensCam doesn't identify people. Click an object instead, like a bottle, a phone or a book.", confidence: "high", facts: [], links: [], similar_images: [] },
    steps: [],
  });
}

async function sendLens(blob, objLabel, score, thumbUrl) {
  if (state.lensBusy || !blob) return;
  state.lensBusy = true;
  $("loadingThumb").src = thumbUrl || "";
  show("lensLoading");
  const form = new FormData();
  form.append("image", blob, "crop.jpg");
  if (objLabel) form.append("label", objLabel);
  if (score != null) form.append("score", String(score));
  try {
    if (!(await serverUp)) {
      renderCard(offlineCard(objLabel, score), thumbUrl);
      return;
    }
    const res = await fetch("api/lens", { method: "POST", body: form });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.error || `The Lens failed (${res.status}).`);
    renderCard(body, thumbUrl);
  } catch (err) {
    $("lensError").textContent = err.message || "The Lens failed.";
    show("lensError");
  } finally {
    state.lensBusy = false;
  }
}

// Same card the server gives in demo mode, built here when there is no server at all.
function offlineCard(label, score) {
  const facts = [];
  if (label && score != null) facts.push(`COCO-SSD detected a ${label} with ${Math.round(score * 100)}% confidence.`);
  facts.push("The full Lens (three CrewAI agents with Gemini and web search) runs when you start the server yourself: see the GitHub README.");
  const links = label
    ? [{ title: `Search Wikipedia for '${label}'`, url: `https://en.wikipedia.org/wiki/Special:Search?search=${encodeURIComponent(label)}` }]
    : [];
  const name = label ? label.replace(/\b\w/g, (c) => c.toUpperCase()) : "Unknown object";
  return {
    offline: true, steps: [],
    result: { name, category: "detected object", summary: "This answer comes from the on-device detector only.",
              confidence: "low", facts, links, similar_images: [] },
  };
}

function safeUrl(url, httpsOnly = false) {
  try {
    const u = new URL(url);
    return (u.protocol === "https:" || (!httpsOnly && u.protocol === "http:")) ? u.href : null;
  } catch {
    return null;
  }
}

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((c) => c != null));
  return node;
}

function renderCard(body, thumbUrl) {
  const r = body.result;
  const card = $("lensCard");
  card.replaceChildren();
  if (body.offline) {
    card.append(el("div", { className: "demo-banner", textContent: "Static demo: this page has no server, so this card comes from the on-device detector only." }));
  } else if (body.demo) {
    card.append(el("div", { className: "demo-banner", textContent: "Demo mode: the server has no Gemini key, so this card comes from the on-device detector only." }));
  }
  const head = el("div", { className: "head" });
  if (thumbUrl) head.append(el("img", { className: "thumb", src: thumbUrl, alt: "Your crop" }));
  head.append(el("div", {},
    el("h3", {}, r.name, el("span", { className: `badge ${r.confidence}`, textContent: r.confidence })),
    el("div", { className: "cat", textContent: r.category })));
  card.append(head, el("p", { textContent: r.summary }));

  if (r.facts && r.facts.length) {
    card.append(el("h4", { textContent: "Facts" }), el("ul", {}, ...r.facts.map((f) => el("li", { textContent: f }))));
  }
  const links = (r.links || []).map((l) => ({ ...l, url: safeUrl(l.url) })).filter((l) => l.url);
  if (links.length) {
    card.append(el("h4", { textContent: "Links" }), el("ul", {}, ...links.map((l) =>
      el("li", {}, el("a", { href: l.url, textContent: l.title || l.url, target: "_blank", rel: "noopener noreferrer" })))));
  }
  const images = (r.similar_images || [])
    .map((i) => ({ ...i, image_url: safeUrl(i.image_url, true), page_url: safeUrl(i.page_url) }))
    .filter((i) => i.image_url && i.page_url);
  if (images.length) {
    card.append(el("h4", { textContent: "Similar images" }), el("div", { className: "similar" }, ...images.map((i) =>
      el("a", { href: i.page_url, target: "_blank", rel: "noopener noreferrer", title: i.title },
        el("img", { src: i.image_url, alt: i.title || "Similar image", loading: "lazy", referrerPolicy: "no-referrer" })))));
  }
  if (body.dropped_links) {
    card.append(el("p", { className: "note", textContent: `Removed ${body.dropped_links} link(s) the Reporter wrote that no search returned.` }));
  }
  if (body.steps && body.steps.length) {
    card.append(el("details", {}, el("summary", { textContent: "How the agents got here" }),
      ...body.steps.map((s) => el("div", { className: "step" }, el("b", { textContent: `${s.agent}: ` }), s.summary))));
  }
  show("lensCard");
}

/* ---------- controls ---------- */

$("btnStart").addEventListener("click", startCamera);

$("btnPause").addEventListener("click", () => {
  state.paused = !state.paused;
  $("btnPause").textContent = state.paused ? "Resume" : "Pause";
  if (state.paused) video.pause(); else video.play();
});

$("btnLensFrame").addEventListener("click", async () => {
  const crop = cropFrame(0, 0, video.videoWidth, video.videoHeight);
  const main = state.objects.filter((o) => o.class !== "person").sort((a, b) => b.score - a.score)[0];
  await sendLens(await canvasBlob(crop), main ? main.class : null, main ? main.score : null,
    crop.toDataURL("image/jpeg", 0.8));
});

$("fileInput").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  const img = await createImageBitmap(file).catch(() => null);
  if (!img) {
    $("lensError").textContent = "That file is not a readable image.";
    show("lensError");
    return;
  }
  const scale = Math.min(1, 1280 / Math.max(img.width, img.height));
  const c = document.createElement("canvas");
  c.width = Math.round(img.width * scale);
  c.height = Math.round(img.height * scale);
  c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
  let top = null;
  if (state.coco) {
    top = (await state.coco.detect(c, 5, 0.5)).filter((o) => o.class !== "person")[0] || null;
  }
  await sendLens(await canvasBlob(c), top ? top.class : null, top ? top.score : null, c.toDataURL("image/jpeg", 0.8));
});

$("tObjects").addEventListener("change", (e) => { state.objectsOn = e.target.checked; });
$("tEmotions").addEventListener("change", (e) => { state.emotionsOn = e.target.checked; });

// Resolves to true when the Lens server answers, false on a static host (GitHub Pages, a static Space).
const serverUp = fetch("api/health").then((r) => r.json()).then((h) => {
  if (h.status !== "ok") throw new Error("no server");
  const chip = $("mode");
  chip.textContent = h.demo_mode ? "demo mode" : "Lens live";
  chip.className = `chip ${h.demo_mode ? "demo" : "live"}`;
  chip.title = h.demo_mode ? "No Gemini key on the server: Lens answers come from the on-device detector" : `Lens agents use ${h.model}`;
  return true;
}).catch(() => {
  const chip = $("mode");
  chip.textContent = "static demo";
  chip.className = "chip demo";
  chip.title = "No Lens server here: detection runs in your browser, Lens answers come from the on-device detector";
  return false;
});

loadModels();
