// Frontend for POST /api/process. No build step.

const $ = (id) => document.getElementById(id);
const files = { scene: null, face: null };
let last = null;          // last API response
let resultImg = null;     // decoded result PNG
let seed = newSeed();     // fixed per image pair, so triangles don't jump between renders
let pickedFace = null;    // face index chosen manually in the picker
let busy = false, rerunQueued = false, debounceTimer = null;

function newSeed() { return Math.floor(Math.random() * 2 ** 31); }

// ---- inputs ----------------------------------------------------------------

function setFile(kind, file) {
  if (!file || !file.type.startsWith("image/")) return;
  files[kind] = file;
  const img = $(`${kind}-preview`);
  img.src = URL.createObjectURL(file);
  img.hidden = false;
  // New pair: fresh seed, forget manual pick and the outline's point count.
  seed = newSeed();
  pickedFace = null;
  last = null;
  $("points").disabled = true;
  $("run").disabled = !(files.scene && files.face);
}

for (const kind of ["scene", "face"]) {
  const drop = $(`${kind}-drop`);
  $(`${kind}-input`).addEventListener("change", (e) => setFile(kind, e.target.files[0]));
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("over");
    setFile(kind, e.dataTransfer.files[0]);
  });
}

const sliders = {
  offset: (v) => Number(v).toFixed(2),
  points: (v) => (pointsIsAll() ? "all" : v),
  outline: (v) => v,
  scale: (v) => v,
  verts: (v) => v,
  falloff: (v) => Number(v).toFixed(1),
  cellline: (v) => v,
};

function pointsIsAll() {
  const s = $("points");
  return s.disabled || Number(s.value) >= Number(s.max);
}

for (const [id, fmt] of Object.entries(sliders)) {
  $(id).addEventListener("input", () => {
    $(`${id}-out`).value = fmt($(id).value);
    // Once there is a result, re-render automatically (CNN stage is cached server-side).
    if (last && last.matched) {
      clearTimeout(debounceTimer);
      debounceTimer = setTimeout(() => run(pickedFace), 400);
    }
  });
}

// ---- API -------------------------------------------------------------------

function setStatus(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

async function run(faceIndex = null) {
  if (busy) { rerunQueued = true; return; }
  const fd = new FormData();
  fd.append("scene", files.scene);
  fd.append("face", files.face);
  fd.append("offset", $("offset").value);
  if (!pointsIsAll()) fd.append("points", $("points").value);
  fd.append("outline_width", $("outline").value);
  fd.append("head_scale", $("scale").value);
  fd.append("n_points", $("verts").value);
  fd.append("falloff", $("falloff").value);
  fd.append("cell_line_width", $("cellline").value);
  fd.append("seed", seed);
  if (faceIndex !== null) fd.append("face_index", faceIndex);

  busy = true;
  $("run").disabled = true;
  setStatus(last && last.matched ? "Updating…" : "Finding the face and tessellating…");
  try {
    const res = await fetch("/api/process", { method: "POST", body: fd });
    const body = await res.json();
    if (!res.ok) throw new Error(typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail));
    last = body;
    if (body.matched) await showResult(body);
    else await showPicker(body);
  } catch (err) {
    setStatus(err.message, true);
  } finally {
    busy = false;
    $("run").disabled = false;
    if (rerunQueued) { rerunQueued = false; run(pickedFace); }
  }
}

$("run").addEventListener("click", () => run(pickedFace));

// ---- result view -----------------------------------------------------------

function loadImage(src) {
  return new Promise((ok, fail) => {
    const img = new Image();
    img.onload = () => ok(img);
    img.onerror = fail;
    img.src = src;
  });
}

function syncPointsSlider(base) {
  const s = $("points");
  const wasAll = pointsIsAll();
  s.max = base;
  s.disabled = false;
  if (wasAll || Number(s.value) > base) s.value = base;
  $("points-out").value = sliders.points(s.value);
}

async function showResult(body) {
  $("picker").hidden = true;
  syncPointsSlider(body.base_points);
  resultImg = await loadImage(`data:image/png;base64,${body.result_png}`);
  $("download").href = resultImg.src;
  const c = body.candidates[body.face_index];
  $("match-info").textContent =
    `Kept face #${body.face_index} (similarity ${c.score.toFixed(2)}) of ${body.candidates.length} detected · ` +
    `${body.bezier.length} control points · area ×${body.offset_area_ratio.toFixed(2)} after offset` +
    (body.bezier.length < body.base_points ? `, ×${body.final_area_ratio.toFixed(2)} after reducing points` : "");
  drawResult();
  $("result").hidden = false;
  setStatus("");
}

function drawBoxes(ctx, candidates, highlight) {
  ctx.lineWidth = Math.max(2, ctx.canvas.width / 400);
  ctx.font = `${Math.max(12, ctx.canvas.width / 60)}px system-ui`;
  candidates.forEach((c, i) => {
    const [x1, y1, x2, y2] = c.box;
    ctx.strokeStyle = ctx.fillStyle = i === highlight ? "#2ecc71" : "#ff5a4e";
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.fillText(`#${i}  ${c.score.toFixed(2)}`, x1, y1 - 6);
  });
}

function drawResult() {
  if (!resultImg) return;
  const cv = $("result-canvas");
  cv.width = resultImg.naturalWidth;
  cv.height = resultImg.naturalHeight;
  const ctx = cv.getContext("2d");
  ctx.drawImage(resultImg, 0, 0);

  if ($("show-outline").checked && last.bezier) {
    const segs = last.bezier;
    ctx.beginPath();
    ctx.moveTo(...segs[0][0]);
    for (const [, c1, c2, p3] of segs) ctx.bezierCurveTo(...c1, ...c2, ...p3);
    ctx.closePath();
    ctx.lineWidth = Math.max(2, cv.width / 500);
    ctx.strokeStyle = "#ffd400";
    ctx.stroke();
    const r = Math.max(2.5, cv.width / 400);
    ctx.lineWidth = Math.max(1, cv.width / 1000);
    ctx.strokeStyle = "rgba(255,255,255,0.7)";
    for (const [p0, c1, c2, p3] of segs) {
      // Handles: p0→c1 and c2→p3.
      ctx.beginPath(); ctx.moveTo(...p0); ctx.lineTo(...c1); ctx.moveTo(...c2); ctx.lineTo(...p3); ctx.stroke();
      ctx.fillStyle = "#ff2fd0";
      ctx.beginPath(); ctx.arc(...p0, r, 0, 2 * Math.PI); ctx.fill();
      ctx.fillStyle = "#fff";
      for (const p of [c1, c2]) { ctx.beginPath(); ctx.arc(...p, r / 2, 0, 2 * Math.PI); ctx.fill(); }
    }
  }
  if ($("show-faces").checked) drawBoxes(ctx, last.candidates, last.face_index);
}

$("show-outline").addEventListener("change", drawResult);
$("show-faces").addEventListener("change", drawResult);

// ---- manual face picker (no confident match) --------------------------------

async function showPicker(body) {
  $("result").hidden = true;
  const sceneImg = await loadImage(URL.createObjectURL(files.scene));
  const cv = $("picker-canvas");
  // Draw at the server's working size so candidate boxes line up.
  [cv.width, cv.height] = body.scene_size;
  const ctx = cv.getContext("2d");
  ctx.drawImage(sceneImg, 0, 0, cv.width, cv.height);
  drawBoxes(ctx, body.candidates, null);
  $("picker").hidden = false;
  setStatus("");
}

$("picker-canvas").addEventListener("click", (e) => {
  if (!last) return;
  const cv = e.currentTarget;
  const rect = cv.getBoundingClientRect();
  const x = (e.clientX - rect.left) * (cv.width / rect.width);
  const y = (e.clientY - rect.top) * (cv.height / rect.height);
  // Pick the box containing the click, else the nearest box centre.
  let best = null, bestD = Infinity;
  last.candidates.forEach((c, i) => {
    const [x1, y1, x2, y2] = c.box;
    const inside = x >= x1 && x <= x2 && y >= y1 && y <= y2;
    const d = inside ? -1 : Math.hypot(x - (x1 + x2) / 2, y - (y1 + y2) / 2);
    if (d < bestD) { bestD = d; best = i; }
  });
  if (best !== null) { pickedFace = best; run(best); }
});
