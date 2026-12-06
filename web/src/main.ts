import { inputWeights, loadNet, predict, type ExportedModel, type Net } from "./net.ts";
import { fromRGBA, toMNIST } from "./preprocess.ts";

interface Sample { index: number; label: number; pixels: number[]; logits: number[]; pred: number }

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const pad = $<HTMLCanvasElement>("pad");
const seen = $<HTMLCanvasElement>("seen");
const weightsCanvas = $<HTMLCanvasElement>("weights");
const ctx = pad.getContext("2d", { willReadFrequently: true })!;

let net: Net;
let samples: Sample[] = [];
let selectedUnit = -1;
let userPickedUnit = false;
let current: Float64Array = new Float64Array(784);
let currentSample: Sample | null = null;

function clearPad() {
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, pad.width, pad.height);
}

// --- drawing -------------------------------------------------------------
let drawing = false;
let last: [number, number] | null = null;
function point(e: PointerEvent): [number, number] {
  const r = pad.getBoundingClientRect();
  return [((e.clientX - r.left) * pad.width) / r.width, ((e.clientY - r.top) * pad.height) / r.height];
}
pad.addEventListener("pointerdown", (e) => {
  if (currentSample) { clearPad(); currentSample = null; }
  drawing = true;
  pad.setPointerCapture(e.pointerId);
  last = point(e);
  stroke(last, last);
});
pad.addEventListener("pointermove", (e) => {
  if (!drawing || !last) return;
  const p = point(e);
  stroke(last, p);
  last = p;
});
const stop = () => { drawing = false; last = null; };
pad.addEventListener("pointerup", stop);
pad.addEventListener("pointercancel", stop);

function stroke(a: [number, number], b: [number, number]) {
  ctx.strokeStyle = "#fff";
  ctx.lineWidth = 20;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(a[0], a[1]);
  ctx.lineTo(b[0], b[1]);
  ctx.stroke();
  schedule();
}

let pending = false;
function schedule() {
  if (pending) return;
  pending = true;
  requestAnimationFrame(() => { pending = false; runFromPad(); });
}

function runFromPad() {
  const { data } = ctx.getImageData(0, 0, pad.width, pad.height);
  current = toMNIST(fromRGBA(data, pad.width, pad.height));
  $("source").textContent = "Your drawing, preprocessed like MNIST.";
  $("parity").textContent = "";
  render();
}

// --- MNIST samples -------------------------------------------------------
let order: number[] = [];
function showSample() {
  if (!samples.length) return;
  if (!order.length) order = samples.map((_, i) => i).sort(() => Math.random() - 0.5);
  const s = samples[order.pop()!]!;
  currentSample = s;
  current = Float64Array.from(s.pixels, (p) => p / 255);
  // Paint it on the pad, 10x, so it's clear what's being classified.
  const img = ctx.createImageData(pad.width, pad.height);
  const k = pad.width / 28;
  for (let y = 0; y < pad.height; y++)
    for (let x = 0; x < pad.width; x++) {
      const v = s.pixels[Math.floor(y / k) * 28 + Math.floor(x / k)]!;
      const o = (y * pad.width + x) * 4;
      img.data[o] = img.data[o + 1] = img.data[o + 2] = v;
      img.data[o + 3] = 255;
    }
  ctx.putImageData(img, 0, 0);
  $("source").textContent = `MNIST test image #${s.index}, label ${s.label} (fed in as-is, no preprocessing).`;
  render();
  const p = predict(net, current);
  let d = 0;
  for (let i = 0; i < 10; i++) d = Math.max(d, Math.abs(p.logits[i]! - s.logits[i]!));
  $("parity").textContent = `NumPy predicted ${s.pred}; max |logit difference| between this page and NumPy: ${d.toExponential(1)}.`;
}

// --- rendering -----------------------------------------------------------
function paintGrid(canvas: HTMLCanvasElement, values: ArrayLike<number>, color: (v: number) => [number, number, number]) {
  const c = canvas.getContext("2d")!;
  const img = c.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const [r, g, b] = color(values[i]!);
    img.data.set([r, g, b, 255], i * 4);
  }
  const tmp = document.createElement("canvas");
  tmp.width = tmp.height = 28;
  tmp.getContext("2d")!.putImageData(img, 0, 0);
  c.imageSmoothingEnabled = false;
  c.drawImage(tmp, 0, 0, canvas.width, canvas.height);
}

const bars = $("bars");
const barEls: { row: HTMLElement; fill: HTMLElement; val: HTMLElement }[] = [];
for (let d = 0; d < 10; d++) {
  const row = document.createElement("div");
  row.className = "bar";
  row.innerHTML = `<span>${d}</span><div class="track"><div class="fill"></div></div><span class="val"></span>`;
  bars.append(row);
  barEls.push({ row, fill: row.querySelector(".fill")!, val: row.querySelector(".val")! });
}

const hiddenGrid = $("hidden");
const cells: HTMLElement[] = [];
for (let i = 0; i < 128; i++) {
  const cell = document.createElement("div");
  cell.title = `unit ${i}`;
  cell.addEventListener("click", () => { userPickedUnit = true; selectUnit(i); });
  hiddenGrid.append(cell);
  cells.push(cell);
}

function selectUnit(i: number) {
  if (selectedUnit >= 0) cells[selectedUnit]!.classList.remove("sel");
  selectedUnit = i;
  cells[i]!.classList.add("sel");
  $("unit-id").textContent = `#${i}`;
  const w = inputWeights(net, i);
  let m = 0;
  for (const v of w) m = Math.max(m, Math.abs(v));
  paintGrid(weightsCanvas, w, (v) => {
    const t = Math.min(1, Math.abs(v) / m);
    return v >= 0 ? [Math.round(255 * t), Math.round(159 * t), Math.round(67 * t)] : [Math.round(78 * t), Math.round(168 * t), Math.round(255 * t)];
  });
}

function render() {
  paintGrid(seen, current, (v) => { const g = Math.round(255 * v); return [g, g, g]; });
  const empty = current.every((v) => v === 0);
  const p = predict(net, current);
  $("pred").textContent = empty ? "" : `${p.pred} (${(100 * p.probs[p.pred]!).toFixed(1)}%)`;
  for (let d = 0; d < 10; d++) {
    const pr = empty ? 0 : p.probs[d]!;
    barEls[d]!.fill.style.width = `${100 * pr}%`;
    barEls[d]!.val.textContent = empty ? "" : `${(100 * pr).toFixed(1)}%`;
    barEls[d]!.row.classList.toggle("top", !empty && d === p.pred);
  }
  const h = p.hidden[0]!;
  let max = 0, arg = 0;
  for (let i = 0; i < h.length; i++) if (h[i]! > max) { max = h[i]!; arg = i; }
  for (let i = 0; i < h.length; i++) {
    const t = empty || max === 0 ? 0 : h[i]! / max;
    cells[i]!.style.background = `rgb(${Math.round(255 * t)}, ${Math.round(159 * t)}, ${Math.round(67 * t)})`;
  }
  if (!empty && !userPickedUnit) selectUnit(arg);
}

$("clear").addEventListener("click", () => {
  clearPad();
  currentSample = null;
  current = new Float64Array(784);
  $("source").textContent = "Draw a single digit 0–9 with your mouse or finger.";
  $("parity").textContent = "";
  render();
});
$("sample").addEventListener("click", showSample);

async function main() {
  clearPad();
  const [m, s] = await Promise.all([
    fetch("./model.json").then((r) => r.json() as Promise<ExportedModel>),
    fetch("./samples.json").then((r) => r.json() as Promise<{ samples: Sample[] }>),
  ]);
  net = loadNet(m);
  samples = s.samples;
  const meta = m.meta as Record<string, number | string>;
  $("meta").textContent =
    `Model ${meta.model}, trained ${meta.epochs} epochs (SGD + momentum ${meta.momentum}, cosine LR from ${meta.lr}, ` +
    `L2 ${meta.weight_decay}, seed ${meta.seed}). Test accuracy on the 10k MNIST test set with these float32 weights: ` +
    `${(100 * Number(meta.test_acc_float32)).toFixed(2)}%.`;
  selectUnit(0);
  showSample();
}
main().catch((e) => { $("source").textContent = `Failed to load the model: ${e}`; });
