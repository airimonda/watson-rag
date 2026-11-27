// One screenshot per state of the demo screen (/display), from headless Chrome, against bench/display_replay.py.
//
//   python bench/display_replay.py serve --port 8311 &
//   node bench/display_shots.mjs --out /tmp/display_shots [--size 1440x900] [--base http://127.0.0.1:8311]
//
// Needs node 22+ (built-in WebSocket) and Chrome.  The page keeps an event stream open, so it never "finishes
// loading": the script waits on window.__displayReady and then on fixed delays.
import { spawn } from "node:child_process";
import { mkdirSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const arg = (name, def) => { const i = process.argv.indexOf("--" + name); return i >= 0 ? process.argv[i + 1] : def; };
const BASE = arg("base", "http://127.0.0.1:8311");
const OUT = arg("out", "/tmp/display_shots");
const [W, H] = arg("size", "1440x900").split("x").map(Number);
const CHROME = arg("chrome", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome");
const PORT = 9333;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
mkdirSync(OUT, { recursive: true });

const chrome = spawn(CHROME, ["--headless=new", "--disable-gpu", "--no-first-run", "--hide-scrollbars=false",
  "--remote-debugging-port=" + PORT, "--user-data-dir=" + mkdtempSync(join(tmpdir(), "display-chrome-")),
  `--window-size=${W},${H}`, "about:blank"], { stdio: "ignore" });
process.on("exit", () => chrome.kill());

async function pageSocket() {
  for (let i = 0; i < 50; i++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
      const p = list.find((t) => t.type === "page");
      if (p) return p.webSocketDebuggerUrl;
    } catch (e) { /* Chrome is starting */ }
    await sleep(200);
  }
  throw new Error("Chrome did not start");
}
const ws = new WebSocket(await pageSocket());
await new Promise((r) => (ws.onopen = r));
let nextId = 1; const pending = new Map();
ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); } };
const cdp = (method, params = {}) => new Promise((res, rej) => {
  const id = nextId++;
  pending.set(id, (d) => (d.error ? rej(new Error(method + ": " + d.error.message)) : res(d.result)));
  ws.send(JSON.stringify({ id, method, params }));
});
const evaluate = async (expr) => (await cdp("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true })).result.value;

await cdp("Page.enable");
await cdp("Emulation.setDeviceMetricsOverride", { width: W, height: H, deviceScaleFactor: 1, mobile: false });

const get = (path) => fetch(BASE + path).then((r) => r.json());
let asks = [];
function ask(question) {                       // typed question; the stream stays open like the pilot page's
  const ctl = new AbortController();
  fetch(BASE + "/api/ask", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question }), signal: ctl.signal })
    .then(async (r) => { const rd = r.body.getReader(); while (!(await rd.read()).done); }).catch(() => {});
  asks.push(ctl);
}
const stop = async () => { await fetch(BASE + "/api/stop", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" }); await sleep(300); };

const report = [];
async function shot(name) {
  await sleep(150);
  const metrics = await evaluate(`(() => {
    const de = document.documentElement, app = document.getElementById('app');
    const bad = [...document.querySelectorAll('#view *, header, footer')].filter(e => e.scrollWidth > e.clientWidth + 2 && getComputedStyle(e).overflowX === 'visible' && e.clientWidth > 0).map(e => e.className || e.tagName).slice(0, 5);
    return {docScrolls: de.scrollHeight > de.clientHeight + 1 || de.scrollWidth > de.clientWidth + 1,
            appOverflow: app.scrollHeight > app.clientHeight + 1, view: current, pill: document.getElementById('pill').innerText, spill: bad};
  })()`);
  const img = await cdp("Page.captureScreenshot", { format: "png" });
  const file = join(OUT, name + ".png");
  writeFileSync(file, Buffer.from(img.data, "base64"));
  report.push({ name, ...metrics });
  console.log(name, JSON.stringify(metrics));
}

await cdp("Page.navigate", { url: BASE + "/display" });
for (let i = 0; i < 50 && !(await evaluate("window.__displayReady === true")); i++) await sleep(200);
await sleep(1500);

// 1. listening, with every voice state
await get("/__replay/voice?state=listening"); await sleep(600); await shot("01_listening");
await get("/__replay/voice?state=hearing"); await sleep(400); await shot("01b_hearing");
await get("/__replay/voice?state=off"); await sleep(400); await shot("01c_voice_off");
await get("/__replay/voice?state=listening"); await sleep(300);

// 2. thinking: a question that never reaches its first SAY
ask("stall: how much was approved for the Davao warehouse, and which region is Davao in?"); await sleep(1700); await shot("02_thinking");
await stop(); await sleep(500); await shot("02b_stopped_back_to_listening");

// 3. answer (the design's), while it speaks and after
ask("compare total 2025 sales for each hub"); await sleep(2600); await shot("03_answer_speaking");
await sleep(5500); await shot("03b_answer_after_speaking");

// 4. an answer with a web step: thinking with two steps, then answer with a web source
ask("how much was approved for the Davao warehouse, and which region is Davao in?"); await sleep(1450); await shot("04_thinking_two_steps");
await sleep(4500); await shot("04b_answer_web");

// 5. math and a long show
ask("what is the fuel model? math"); await sleep(3500); await shot("05_answer_math");
ask("list every hub, long"); await sleep(3500); await shot("06_answer_long_scrolls_inside");

// 6. a picture as the source
ask("what does the incident chart show?"); await sleep(3000); await shot("07_answer_picture_source");

// 7. a spoken question and a failing one
await get("/__replay/voice_turn?q=" + encodeURIComponent("how many reefer trucks does the fleet have?")); await sleep(1500); await shot("08_spoken_answer");
await sleep(5000);
ask("fail please"); await sleep(1500); await shot("09_error_apology");
await sleep(500);

// 8. the event stream is down
await evaluate("S.online = false; S.offlineSince = 0; render(); 1"); await sleep(300); await shot("10_reconnecting");
await evaluate("S.online = true; render(); 1");

// 9. reading documents
await get("/__replay/ingest?phase=A&done=240"); await sleep(2800); await shot("11_ingest_text_running");
await get("/__replay/ingest?phase=B&caps=250"); await sleep(1500);
await get("/__replay/ingest?phase=B&caps=285"); await sleep(3500);
await get("/__replay/ingest?phase=B&caps=302"); await sleep(1800); await shot("12_ingest_captions_running");
await get("/__replay/ingest?phase=done&caps=463"); await sleep(2800); await shot("13_listening_after_ingest");

writeFileSync(join(OUT, "report.json"), JSON.stringify(report, null, 1));
const bad = report.filter((r) => r.docScrolls || r.appOverflow);
console.log(bad.length ? "SCROLLING IN: " + bad.map((r) => r.name).join(", ") : "no page scrollbars in any state");
asks.forEach((c) => c.abort());
ws.close(); chrome.kill(); process.exit(0);
