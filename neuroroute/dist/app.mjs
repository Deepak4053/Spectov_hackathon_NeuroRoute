import { COMPONENTS, createHistory, runInference } from "./engine.mjs";
import { benchmark, presets } from "./benchmark.mjs";
import { loadSample, prepareAttachment } from "./media.mjs";

const icons = {
  logo: '<path d="M5 12h4l4-5h5M9 12l4 5h5"/><circle cx="5" cy="12" r="1.3" fill="currentColor"/><circle cx="18" cy="7" r="1.3" fill="currentColor"/><circle cx="18" cy="17" r="1.3" fill="currentColor"/>',
  terminal: '<rect x="3" y="5" width="18" height="14" rx="3"/><path d="m7 9 3 3-3 3m6 0h4"/>',
  chart: '<path d="M3 3v18h18M8 16v-4m5 4V8m5 8V5"/>',
  git: '<rect x="2.8" y="9" width="5.5" height="6" rx="1"/><rect x="15.7" y="3" width="5.5" height="6" rx="1"/><rect x="15.7" y="15" width="5.5" height="6" rx="1"/><path d="M8.3 12h3.3m0 0V6h4.1m-4.1 6v6h4.1"/>',
  grid: '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
  download: '<path d="M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4"/>',
  paperclip: '<path d="m8 13 6.5-6.5a2 2 0 0 1 3 3l-8 8a4 4 0 0 1-6-6l9-9a5.5 5.5 0 1 1 8 8l-9 9"/>',
  x: '<path d="m6 6 12 12M6 18 18 6"/>',
  sliders: '<path d="M4 7h9m4 0h3M4 17h3m4 0h9"/><circle cx="15" cy="7" r="2"/><circle cx="9" cy="17" r="2"/>',
  chevron: '<path d="m6 9 6 6 6-6"/>',
  play: '<path d="M7 4.8 20 12 7 19.2z" fill="currentColor" stroke="none"/>',
  message: '<path d="M20 15a3 3 0 0 1-3 3H9l-5 3v-6a3 3 0 0 1-1-2.2V7a3 3 0 0 1 3-3h11a3 3 0 0 1 3 3z"/><path d="M8 9h8m-8 4h5"/>',
  activity: '<path d="M3 12h4l3-7 4 14 3-7h4"/>',
  scan: '<path d="M9 3H5a2 2 0 0 0-2 2v4m12-6h4a2 2 0 0 1 2 2v4m-6 12h4a2 2 0 0 0 2-2v-4M9 21H5a2 2 0 0 1-2-2v-4m1-3h16"/>',
  database: '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
  calculator: '<rect x="5" y="2.8" width="14" height="18.4" rx="2"/><path d="M8.5 7h7m-7 5h1m5 0h1m-7 4h1m5 0h1"/>',
  image: '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8" cy="8" r="1.5"/><path d="m3 17 5-5 4 4 3-3 6 6"/>',
  audio: '<path d="M3 10v4m4-8v12m5-15v18m5-15v12m4-8v4"/>',
  cpu: '<rect x="6" y="6" width="12" height="12" rx="2"/><rect x="10" y="10" width="4" height="4" rx=".5"/><path d="M9 3v3m6-3v3m-6 12v3m6-3v3M3 9h3m-3 6h3m12-6h3m-3 6h3"/>',
  shield: '<path d="M12 2 20 6v5c0 5-3.5 8.2-8 11-4.5-2.8-8-6-8-11V6z"/><path d="m8.5 11.8 2.3 2.3 4.7-4.6"/>',
  layers: '<path d="m12 3 9 5-9 5-9-5zm-8 9 8 4.5 8-4.5m-16 4 8 4.5 8-4.5"/>',
  sparkles: '<path d="m11 3 2.3 6.7L20 12l-6.7 2.3L11 21l-2.3-6.7L2 12l6.7-2.3zM19 3v4m-2-2h4"/>',
  book: '<path d="M12 6v15m0-15C9 3 6 3 3 4v15c3-1 6-1 9 2 3-3 6-3 9-2V4c-3-1-6-1-9 2z"/>',
  zap: '<path d="m13 2-9 12h7l-1 8 10-12h-7z"/>',
  check: '<path d="m5 12 4 4L19 6"/>',
  clock: '<circle cx="12" cy="12" r="8.5"/><path d="M12 7v5l3 2"/>',
  minus: '<path d="M6 12h12"/>',
};
const iconMarkup = name => `<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">${icons[name] ?? ""}</svg>`;
const icon = name => `<span data-icon="${name}">${iconMarkup(name)}</span>`;
const $ = id => document.getElementById(id);
const number = (value, places = 1) => Number(value.toFixed(places)).toLocaleString("en-US");
const milliseconds = value => `${value < 1 ? value.toFixed(3) : number(value, 2)} ms`;
const html = value => String(value).replace(/[&<>"']/g, character => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[character]);
for (const element of document.querySelectorAll("[data-icon]")) element.innerHTML = iconMarkup(element.dataset.icon);

const views = ["playground", "benchmark", "architecture"];
function switchView() {
  const target = location.hash.slice(1);
  const active = views.includes(target) ? target : "playground";
  for (const name of views) $(name).hidden = name !== active;
  for (const link of document.querySelectorAll("[data-view]")) {
    const selected = link.dataset.view === active;
    link.classList.toggle("active", selected);
    if (selected) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  $("current-view").textContent = active[0].toUpperCase() + active.slice(1);
  if (active === "playground") requestAnimationFrame(() => { drawHero(); drawGraphLinks(); });
}
window.addEventListener("hashchange", switchView);

function fitCanvas(canvas) {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!(width && height)) return null;
  const scale = window.devicePixelRatio || 1;
  canvas.width = width * scale;
  canvas.height = height * scale;
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  return { ctx, width, height };
}

function drawHero() {
  const canvas = fitCanvas($("hero-art"));
  if (!canvas) return;
  const { ctx, width, height } = canvas;
  const point = (x, y) => [x * width, y * height];
  const [root, hub, top, middle, lower, end, outer] = [
    point(.22,.55), point(.47,.55), point(.62,.23), point(.69,.55),
    point(.61,.83), point(.87,.74), point(.89,.34)
  ];
  const gradient = ctx.createLinearGradient(0, 0, width, 0);
  gradient.addColorStop(0,"#6f64ff00");
  gradient.addColorStop(.40,"#8573ff80");
  gradient.addColorStop(1,"#6bf2d9a0");
  for (let x = 10; x < width; x += 17) for (let y = 9; y < height; y += 17) {
    ctx.fillStyle = `rgba(170, 166, 253, ${0.04 + 0.14 * x / width})`;
    ctx.fillRect(x, y, 1, 1);
  }
  for (const [start, finish] of [[root,hub],[hub,top],[hub,middle],[hub,lower],[middle,end],[top,outer],[lower,end]]) {
    const midX = (start[0] + finish[0]) / 2;
    ctx.strokeStyle = gradient;
    ctx.lineWidth = 1.35;
    ctx.beginPath();
    ctx.moveTo(...start);
    ctx.bezierCurveTo(midX, start[1], midX, finish[1], ...finish);
    ctx.stroke();
  }
  for (const [index, position] of [root, hub, top, middle, lower, end, outer].entries()) {
    const main = index === 1 || index === 3;
    const color = index >= 5 ? "#70e3d4" : "#ab9cff";
    const [x, y] = position;
    ctx.fillStyle = main ? "#403880" : "#22254d";
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.arc(x, y, main ? 13 : 7, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.shadowColor = color;
    ctx.shadowBlur = 12;
    ctx.beginPath();
    ctx.arc(x, y, main ? 4.5 : 2.5, 0, 2 * Math.PI);
    ctx.fill();
    ctx.shadowBlur = 0;
    if (main) {
      ctx.strokeStyle = "#aa9aff40";
      ctx.beginPath();
      ctx.arc(x, y, 22, 0, 2 * Math.PI);
      ctx.stroke();
    }
  }
}

const history = createHistory();
let attachment = null;
let uploadSequence = 0;
let busy = false;
let startingAttachment = false;
let activePreset = 1;
let lastGraph = null;
let lastRun = null;
let frame;
const sampleCache = new Map();
function sample(type) {
  if (!sampleCache.has(type)) {
    sampleCache.set(type, loadSample(type).catch(error => {
      sampleCache.delete(type);
      throw error;
    }));
  }
  return sampleCache.get(type);
}

function showError(message = "") {
  $("form-error").hidden = !message;
  $("form-error").textContent = message;
}
function renderPrompt() {
  $("prompt-count").textContent = `${$("prompt").value.length.toLocaleString("en-US")} / 3,000`;
  for (const button of $("presets").children) button.setAttribute("aria-pressed", String(Number(button.dataset.index) === activePreset));
}
function renderAttachment() {
  $("attachment-name").textContent = startingAttachment ? "Preparing attachment…" : attachment?.name || "";
  $("clear-attachment").hidden = !attachment && !startingAttachment;
  $("run").disabled = busy || startingAttachment;
}
async function loadAttachment(load) {
  const sequence = ++uploadSequence;
  startingAttachment = true;
  renderAttachment();
  try {
    const result = await load();
    if (sequence === uploadSequence) attachment = result;
  } catch (error) {
    if (sequence === uploadSequence) {
      attachment = null;
      showError(error.message || "Unable to read the selected file.");
    }
  } finally {
    if (sequence === uploadSequence) {
      startingAttachment = false;
      renderAttachment();
    }
  }
}
function clearAttachment() {
  uploadSequence++;
  startingAttachment = false;
  attachment = null;
  $("file").value = "";
  renderAttachment();
}

$("presets").innerHTML = presets.map((preset, index) => `<button type="button" class="preset" data-index="${index}">${icon(preset.icon)}${html(preset.label)}</button>`).join("");
$("presets").addEventListener("click", async event => {
  const button = event.target.closest("[data-index]");
  if (!button) return;
  activePreset = Number(button.dataset.index);
  const preset = presets[activePreset];
  $("prompt").value = preset.prompt;
  showError();
  clearAttachment();
  renderPrompt();
  if (preset.media) await loadAttachment(() => sample(preset.media));
});
$("prompt").addEventListener("input", () => { activePreset = null; renderPrompt(); showError(); });
$("file").addEventListener("change", async () => {
  const [file] = $("file").files;
  if (!file) return;
  showError();
  activePreset = null;
  renderPrompt();
  await loadAttachment(() => prepareAttachment(file));
});
$("clear-attachment").addEventListener("click", () => {
  clearAttachment();
  activePreset = null;
  renderPrompt();
});
$("request-form").addEventListener("keydown", event => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    if (!busy && !startingAttachment) $("request-form").requestSubmit();
  }
});

function renderGraph(state) {
  lastGraph = state;
  const graph = $("graph");
  const groups = new Map();
  const depths = new Map();
  const parents = new Map();
  for (const { from, to } of state.edges) {
    if (!parents.has(to)) parents.set(to, []);
    parents.get(to).push(from);
  }
  for (const node of state.nodes) {
    const depth = Math.max(0, ...(parents.get(node.id) || []).map(parent => depths.get(parent) || 0)) + 1;
    depths.set(node.id, depth);
    if (!groups.has(depth)) groups.set(depth, []);
    groups.get(depth).push(node);
  }
  const statuses = { done: "check", queued: "clock", running: "activity", failed: "x", skipped: "minus" };
  const stage = state.mode === "fixed" ? "Fixed pipeline" : state.plan?.route;
  $("route-badge").hidden = !stage;
  $("route-badge").textContent = stage || "";
  const rows = [...groups.values()].map(nodes => `<div class="graph-row ${nodes.length > 1 ? "multi" : ""}">${nodes.map(node => {
    const status = `${node.status}${node.note ? ` · ${node.note}` : ""}`;
    return `<div class="graph-node ${node.status} ${node.phase === "escalation" ? "escalation" : ""}" data-node="${node.id}" title="${html(status)}">
      <span class="node-icon" data-icon="${COMPONENTS[node.component].icon}">${iconMarkup(COMPONENTS[node.component].icon)}</span>
      <b>${html(node.label)}</b><span class="node-status" data-icon="${statuses[node.status]}" aria-label="${html(status)}">${iconMarkup(statuses[node.status])}</span></div>`;
  }).join("")}</div>`).join("");
  graph.innerHTML = `<canvas class="connectors" aria-hidden="true"></canvas><div class="graph-row"><div class="graph-signal" data-node="input">${icon("terminal")} Request</div></div>${rows}`;
  drawGraphLinks();
}
function drawGraphLinks() {
  const graph = $("graph");
  const surface = graph.querySelector("canvas");
  if (!lastGraph || !surface) return;
  const canvas = fitCanvas(surface);
  if (!canvas) return;
  const { ctx } = canvas;
  const bounds = graph.getBoundingClientRect();
  const edges = [{ from: "input", to: lastGraph.nodes[0]?.id }, ...lastGraph.edges];
  const byId = new Map([...graph.querySelectorAll("[data-node]")].map(element => [element.dataset.node, element]));
  for (const { from, to } of edges) {
    const source = byId.get(from)?.getBoundingClientRect();
    const targetElement = byId.get(to);
    const target = targetElement?.getBoundingClientRect();
    if (!source || !target) continue;
    const a = [source.left + source.width / 2 - bounds.left, source.bottom - bounds.top];
    const b = [target.left + target.width / 2 - bounds.left, target.top - bounds.top];
    const mid = (a[1] + b[1]) / 2;
    ctx.strokeStyle = targetElement.classList.contains("escalation") ? "#d09a42" : "#9e8ffa";
    ctx.lineWidth = 1.35;
    ctx.beginPath();
    ctx.moveTo(...a);
    ctx.bezierCurveTo(a[0], mid, b[0], mid, ...b);
    ctx.stroke();
  }
}
new ResizeObserver(drawHero).observe($("hero-art"));
new ResizeObserver(drawGraphLinks).observe($("graph"));

function renderTrace(state) {
  const signals = state.plan?.signals.join(", ") || "No signals";
  const complexity = state.plan?.complexity || "Unknown";
  const notes = state.events.map(event => `<li>${html(event)}</li>`).join("");
  const steps = state.nodes.map(node => `<li>${html(node.label)} · ${html(node.status)}${node.ms === undefined ? "" : ` · ${milliseconds(node.ms)}`}${node.note ? ` · ${html(node.note)}` : ""}</li>`).join("");
  $("trace-details").innerHTML = `<p><b>${html(complexity)} complexity</b> · ${html(signals)}</p><ul class="trace-list">${notes}${steps}</ul>`;
}
$("toggle-trace").addEventListener("click", () => {
  const open = $("trace-details").hidden;
  $("toggle-trace").setAttribute("aria-expanded", String(open));
  $("toggle-trace").innerHTML = `${open ? "Hide trace" : "View trace"} ${icon("chevron")}`;
  $("trace-details").hidden = !open;
  if (lastRun) renderTrace(lastRun);
});

async function geminiProvider(prompt, { timeoutMs }) {
  const response = await fetch(new URL("./api/gemini", import.meta.url), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt, timeoutMs }),
    signal: AbortSignal.timeout(Math.ceil(timeoutMs)),
  });
  if (!response.ok) throw new Error("Gemini request failed.");
  return response.json();
}

function renderResult(result) {
  lastRun = result;
  renderGraph(result);
  renderTrace(result);
  $("answer").textContent = result.answer.text;
  $("result-status").hidden = false;
  $("result-status").textContent = result.status;
  $("result-status").className = `tag status-tag ${["Verified", "Accepted"].includes(result.status) ? "" : result.status === "External draft" ? "external" : "caution"}`;
  $("citations").hidden = !result.answer.sources.length;
  $("citations").innerHTML = result.answer.sources.map(source => `<span class="citation">${icon("book")}${html(source.title)} <em>${html(source.section)}</em></span>`).join("");
  $("metric-latency").textContent = milliseconds(result.ms);
  $("metric-cost").textContent = `${result.units} CU`;
  $("budget-label").textContent = `of ${result.budget} CU budget`;
  $("metric-confidence").textContent = `${Math.round(result.confidence * 100)}%`;
  $("metric-calls").textContent = result.calls;
  $("token-label").textContent = result.tokens == null ? "External requests" : `${number(result.tokens)} provider tokens`;
}

async function run() {
  if (busy || startingAttachment) return;
  const prompt = $("prompt").value;
  if (!prompt.trim() && !attachment) {
    showError("Enter a prompt or attach a file to start.");
    $("prompt").focus();
    return;
  }
  busy = true;
  renderAttachment();
  showError();
  $("run").innerHTML = `${icon("activity")} Running…`;
  $("result-status").hidden = true;
  $("citations").hidden = true;
  $("answer").textContent = "Running inference…";
  try {
    const result = await runInference({
      prompt, attachment, mode: $("mode").value, budget: Number($("budget").value), deadlineMs: Number($("deadline").value),
      threshold: Number($("threshold").value), provider: $("gemini").checked ? geminiProvider : null, history,
      onUpdate: state => {
        lastGraph = state;
        if (!frame) frame = requestAnimationFrame(() => { frame = null; renderGraph(lastGraph); });
      },
    });
    cancelAnimationFrame(frame);
    frame = null;
    renderResult(result);
  } catch (error) {
    showError(error.message || "Inference failed.");
    $("answer").textContent = "The current run did not complete.";
  } finally {
    busy = false;
    renderAttachment();
    $("run").innerHTML = `${icon("play")} Run inference`;
  }
}
$("request-form").addEventListener("submit", event => { event.preventDefault(); void run(); });

let benchmarkResult;
function benchmarkCard(label, value, detail) {
  return `<div class="panel bench-card"><h3>${html(label)}</h3><strong>${html(value)}</strong><p>${html(detail)}</p></div>`;
}
function renderBenchmark(result) {
  const { adaptive, fixed, computeSaved, rows } = result;
  $("benchmark-summary").innerHTML = [
    benchmarkCard("Mean compute savings", `${number(computeSaved)}%`, `${number(adaptive.units, 2)} vs ${number(fixed.units, 2)} CU per case`),
    benchmarkCard("Adaptive case pass rate", `${adaptive.passed} / ${adaptive.total}`, `Fixed pipeline passed ${fixed.passed} of ${fixed.total}`),
    benchmarkCard("Median engine latency", milliseconds(adaptive.p50), `Fixed pipeline ${milliseconds(fixed.p50)}`),
    benchmarkCard("95th-percentile latency", milliseconds(adaptive.p95), `Fixed pipeline ${milliseconds(fixed.p95)}`),
  ].join("");
  $("benchmark-summary").hidden = false;
  const resultCell = result => `<span class="${result.passed ? "result-pass" : "result-fail"}">${result.passed ? "Pass" : "Fail"}</span>`;
  $("benchmark-table").innerHTML = `<table>
    <thead><tr><th scope="col">Test case</th><th scope="col">Capability</th><th scope="col">Adaptive</th><th scope="col">Fixed</th><th scope="col">Adaptive CU</th><th scope="col">Fixed CU</th><th scope="col">Adaptive time</th><th scope="col">Fixed time</th></tr></thead>
    <tbody>${rows.map(row => `<tr><th scope="row" title="${html(row.prompt)}">${html(row.name)}</th><td>${html(row.group)}</td><td title="${html(row.adaptive.answer)}">${resultCell(row.adaptive)}</td><td title="${html(row.fixed.answer)}">${resultCell(row.fixed)}</td><td>${row.adaptive.units}</td><td>${row.fixed.units}</td><td>${milliseconds(row.adaptive.ms)}</td><td>${milliseconds(row.fixed.ms)}</td></tr>`).join("")}</tbody></table>`;
}
$("run-benchmark").addEventListener("click", async () => {
  $("run-benchmark").disabled = true;
  $("benchmark-progress").textContent = "Preparing benchmark fixtures…";
  try {
    const [image, audio] = await Promise.all([sample("image"), sample("audio")]);
    benchmarkResult = await benchmark({
      attachments: { image, audio },
      onProgress: async (completed, total) => {
        $("benchmark-progress").textContent = `Running case ${completed} of ${total}…`;
        if (completed % 5 === 0) await new Promise(resolve => setTimeout(resolve, 0));
      },
    });
    renderBenchmark(benchmarkResult);
    $("benchmark-progress").textContent = `Completed ${benchmarkResult.rows.length} cases in both modes · ${benchmarkResult.repeats} timing runs per case · 0 API calls`;
    $("download-results").hidden = false;
    $("run-benchmark").innerHTML = `${icon("play")} Run again`;
  } catch (error) {
    $("benchmark-progress").textContent = error.message || "The benchmark failed.";
  } finally {
    $("run-benchmark").disabled = false;
  }
});
$("download-results").addEventListener("click", () => {
  const rows = [["Case", "Group", "Prompt", "Adaptive status", "Fixed status", "Adaptive pass", "Fixed pass", "Adaptive CU", "Fixed CU", "Adaptive ms", "Fixed ms"]];
  for (const { name, group, prompt, adaptive, fixed } of benchmarkResult.rows) {
    rows.push([name, group, prompt, adaptive.status, fixed.status, adaptive.passed, fixed.passed, adaptive.units, fixed.units, adaptive.ms, fixed.ms]);
  }
  const csv = rows.map(row => row.map(value => `"${String(value).replaceAll('"', '""')}"`).join(",")).join("\r\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "neuroroute-benchmark.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

const descriptions = {
  estimate: "Rule-based estimator for request features, complexity, and risk.",
  retrieval: "BM25-ranked lookup over the main Northstar handbook.",
  calculate: "Bounded arithmetic parser with operator precedence.",
  media: "Pixel sampling and first-channel audio signal analysis.",
  respond: "Local fact matching and composition from component evidence.",
  verify: "Cited-fact matching, arithmetic replay, and stop decisions.",
  deep: "A second BM25 search including the handbook appendices.",
  gemini: "Optional model for low-confidence general text. At most one request.",
};
$("component-list").innerHTML = Object.entries(COMPONENTS).map(([key, component]) => `<article class="component">${icon(component.icon)}<div><h3>${html(component.name)}</h3><p>${html(descriptions[key])}</p></div><span class="tag">${component.units} CU</span></article>`).join("");

function discoverProvider() {
  fetch(new URL("./api/status", import.meta.url), { headers: { Accept: "application/json" } }).then(async response => {
    if (!response.ok || !response.headers.get("Content-Type")?.includes("application/json")) return;
    const config = await response.json();
    if (config.gemini) {
      $("gemini").disabled = false;
      $("runtime-status").textContent = "Gemini available";
      $("provider-hint").textContent = `Opt in to send eligible low-confidence general prompts to ${config.model}.`;
    }
  }).catch(() => {});
}
$("prompt").value = presets[activePreset].prompt;
renderPrompt();
switchView();
discoverProvider();
void run();
