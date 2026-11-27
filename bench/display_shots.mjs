// One screenshot per state of the Watson screen (/), from headless Chrome, against bench/display_replay.py.
//
//   python bench/display_replay.py serve --port 8311 &
//   node bench/display_shots.mjs --out /tmp/display_shots [--size 1440x900] [--base http://127.0.0.1:8311]
//
// Needs node 22+ (built-in WebSocket) and Chrome.  The page keeps an event stream open, so it never "finishes
// loading": the script waits on window.__displayReady and then on fixed delays.  The last part drives the operator
// layer (collection menu, drag hint, upload, typed question, Esc) with real key events and a real, throttled upload.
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
function ask(question) {                       // typed question; the stream is read to its end, as the page does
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

await cdp("Page.navigate", { url: BASE + "/" });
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

// 10. the operator layer: collection menu, drag hint, typed question, upload
const key = async (k, code, vk, text) => {
  await cdp("Input.dispatchKeyEvent", { type: "keyDown", key: k, code, windowsVirtualKeyCode: vk, text });
  await cdp("Input.dispatchKeyEvent", { type: "keyUp", key: k, code, windowsVirtualKeyCode: vk });
};
const check = (name, ok) => { console.log((ok ? "ok   " : "FAIL ") + name); if (!ok) process.exitCode = 1; };
const dragEvents = (types, name, bytes) => evaluate(`(() => {
  const dt = new DataTransfer(); dt.items.add(new File([new Uint8Array(${bytes || 10})], ${JSON.stringify(name)}));
  for (const t of ${JSON.stringify(types)}) document.body.dispatchEvent(new DragEvent(t, { dataTransfer: dt, bubbles: true, cancelable: true }));
  return true; })()`);
await sleep(1500);
await evaluate("document.getElementById('coll').click(); 1"); await sleep(500); await shot("14_menu_open");
check("menu items are buttons", await evaluate("[...document.querySelectorAll('#menu button.mi')].length >= 3"));
await key("ArrowDown", "ArrowDown", 40); await sleep(200); await shot("14b_menu_keyboard_focus");
await key("Escape", "Escape", 27); await sleep(200);
check("Esc closes the menu", await evaluate("document.getElementById('menu').classList.contains('hidden') && document.activeElement.id === 'coll'"));
await evaluate("document.getElementById('coll').click(); 1"); await sleep(300);
await evaluate("document.body.dispatchEvent(new MouseEvent('mousedown', { bubbles: true })); 1"); await sleep(200);
check("outside click closes the menu", await evaluate("document.getElementById('menu').classList.contains('hidden')"));

await dragEvents(["dragenter", "dragover"], "documents.zip"); await sleep(300); await shot("15_drag_hint");
await evaluate("document.body.dispatchEvent(new DragEvent('dragleave', { bubbles: true, cancelable: true, dataTransfer: (() => { const d = new DataTransfer(); d.items.add(new File(['x'], 'a.zip')); return d; })() })); 1");
await sleep(200);
check("drag hint goes away on leave", await evaluate("document.getElementById('drop').classList.contains('hidden')"));
await dragEvents(["dragenter", "dragover", "drop"], "notes.txt"); await sleep(300); await shot("15b_not_a_zip");

await key("/", "Slash", 191, "/"); await sleep(250);
check("'/' opens the ask box", await evaluate("!document.getElementById('askbox').classList.contains('hidden') && document.activeElement.id === 'askin'"));
check("'/' typed into the box is text, not a shortcut", (await cdp("Input.insertText", { text: "stall: what did the board approve for Davao?" }), await evaluate("document.getElementById('askin').value.endsWith('Davao?')")));
await shot("16_ask_box_open");
await key("Enter", "Enter", 13, "\r"); await sleep(1500);
check("typed question starts a turn", await evaluate("current === 'thinking'"));
check("ask box closed after Enter", await evaluate("document.getElementById('askbox').classList.contains('hidden')"));
await shot("17_typed_question_thinking");
await key("Escape", "Escape", 27); await sleep(900);
check("Esc stops the running turn", await evaluate("current === 'listen'"));

await cdp("Network.enable");
await cdp("Network.emulateNetworkConditions", { offline: false, latency: 0, downloadThroughput: -1, uploadThroughput: 3_000_000 });
await dragEvents(["dragenter", "dragover", "drop"], "q4_documents.zip", 12_000_000); await sleep(2200); await shot("18_upload_in_progress");
await sleep(3500);
await cdp("Network.emulateNetworkConditions", { offline: false, latency: 0, downloadThroughput: -1, uploadThroughput: -1 });
await sleep(1500); await shot("19_after_upload_reading");
check("the reading screen takes over after an upload", await evaluate("current === 'ingest'"));
await dragEvents(["dragenter", "dragover", "drop"], "second.zip", 1000); await sleep(400); await shot("19b_already_reading");
check("a second zip is refused", await evaluate("document.getElementById('note').textContent.includes('Already reading')"));
await get("/__replay/ingest?phase=none"); await sleep(2500);

writeFileSync(join(OUT, "report.json"), JSON.stringify(report, null, 1));
const bad = report.filter((r) => r.docScrolls || r.appOverflow);
console.log(bad.length ? "SCROLLING IN: " + bad.map((r) => r.name).join(", ") : "no page scrollbars in any state");
asks.forEach((c) => c.abort());
ws.close(); chrome.kill(); process.exit(0);
