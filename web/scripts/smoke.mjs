// Headless-Chrome smoke test of the built demo, no dependencies: draws a few
// digits with real mouse events, reads back the page's prediction, and saves
// a screenshot after the last one.
// usage: node scripts/smoke.mjs <url> [out.png]
import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";

const [url, out] = process.argv.slice(2);
const port = 9700 + Math.floor(Math.random() * 100);
const chrome = spawn("google-chrome", ["--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
  `--remote-debugging-port=${port}`, `--user-data-dir=/tmp/nn-chrome-${port}`, "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let targets;
for (let i = 0; i < 50; i++) { try { targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); break; } catch { await sleep(200); } }
const ws = new WebSocket(targets.find((t) => t.type === "page").webSocketDebuggerUrl);
await new Promise((r) => (ws.onopen = r));
let id = 0; const pending = new Map();
ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); } };
const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const evaluate = async (expr) => (await send("Runtime.evaluate", { expression: expr, returnByValue: true })).result.result.value;

await send("Emulation.setDeviceMetricsOverride", { width: 1180, height: 860, deviceScaleFactor: 1, mobile: false });
await send("Page.enable");
await send("Page.navigate", { url });
await sleep(2500);
const sampleText = await evaluate("document.getElementById('parity').textContent");
const box = await evaluate("(() => { const r = document.getElementById('pad').getBoundingClientRect(); return [r.left, r.top, r.width]; })()");
const [left, top, size] = box;

// Strokes in pad coordinates (0..280), one or more polylines per digit.
const digits = {
  1: [[[150, 50], [148, 120], [146, 190], [145, 240]]],
  7: [[[70, 60], [140, 58], [210, 60], [180, 120], [150, 180], [130, 240]]],
  0: [[[140, 50], [95, 75], [80, 140], [95, 205], [140, 235], [185, 205], [200, 140], [185, 75], [140, 50]]],
};
const results = {};
for (const [digit, strokes] of Object.entries(digits)) {
  await evaluate("document.getElementById('clear').click()");
  for (const pts of strokes) {
    const at = ([x, y]) => ({ x: left + (x * size) / 280, y: top + (y * size) / 280 });
    await send("Input.dispatchMouseEvent", { type: "mousePressed", ...at(pts[0]), button: "left", buttons: 1, clickCount: 1 });
    for (let i = 1; i < pts.length; i++) {
      const [a, b] = [pts[i - 1], pts[i]];
      for (let t = 1; t <= 8; t++) {
        await send("Input.dispatchMouseEvent", { type: "mouseMoved", ...at([a[0] + ((b[0] - a[0]) * t) / 8, a[1] + ((b[1] - a[1]) * t) / 8]), button: "left", buttons: 1 });
      }
    }
    await send("Input.dispatchMouseEvent", { type: "mouseReleased", ...at(pts[pts.length - 1]), button: "left", buttons: 0, clickCount: 1 });
  }
  await sleep(300);
  results[digit] = await evaluate("document.getElementById('pred').textContent");
}
console.log(JSON.stringify({ sample: sampleText, drawn: results }, null, 2));
if (out) {
  const r = await send("Page.captureScreenshot", { format: "png" });
  writeFileSync(out, Buffer.from(r.result.data, "base64"));
}
ws.close(); chrome.kill(); process.exit(0);
