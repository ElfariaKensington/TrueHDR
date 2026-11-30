// Minimal CDP driver for u4k against a running Safarium/Chromium (remote debugging on :9222).
//   node cdp.mjs open <url>                 open a new tab (prints target id)
//   node cdp.mjs inject [file]              evaluate u4k.js (default) in the YouTube tab
//   node cdp.mjs net <weights.json>         start the trained u4k-net (stops any running u4k first)
//   node cdp.mjs eval '<js expr>'           evaluate an expression (awaits promises), prints JSON
//   node cdp.mjs shot <out.png> [x y w h]   screenshot (CSS px clip), scale 2
//   node cdp.mjs key <char>                 trusted key press (e.g. f = YouTube fullscreen; needs a real gesture)
// Env: CDP_PORT (9222), CDP_MATCH (substring of the tab URL, default the training video WwA_7QyqtGI)
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
const PORT = process.env.CDP_PORT || 9222, MATCH = process.env.CDP_MATCH || 'watch?v=WwA_7QyqtGI';
const here = dirname(fileURLToPath(import.meta.url));
const [cmd, ...args] = process.argv.slice(2);
const http = async (path, method = 'GET') => (await fetch(`http://127.0.0.1:${PORT}${path}`, { method })).json();

if (cmd === 'open') { const t = await http('/json/new?' + encodeURIComponent(args[0]), 'PUT'); console.log(t.id); process.exit(0); }

const tabs = (await http('/json/list')).filter(t => t.type === 'page' && t.url.includes(MATCH));
if (!tabs.length) { console.error('no tab matching ' + MATCH); process.exit(2); }
const ws = new WebSocket(tabs[0].webSocketDebuggerUrl);
await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
let id = 0; const pend = new Map();
ws.onmessage = m => { const d = JSON.parse(m.data); if (d.id && pend.has(d.id)) { pend.get(d.id)(d); pend.delete(d.id); } };
const send = (method, params = {}) => new Promise(r => { const i = ++id; pend.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const evaluate = async expr => {
  const r = await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true, userGesture: true });
  if (r.error) return { cdpError: r.error };
  if (r.result.exceptionDetails) return { exception: r.result.exceptionDetails.exception?.description || r.result.exceptionDetails.text };
  return r.result.result.value;
};
let out;
if (cmd === 'inject') out = await evaluate(readFileSync(args[0] || join(here, 'u4k.js'), 'utf8'));
else if (cmd === 'net') {
  await evaluate(`(()=>{ try { window.__u4k && window.__u4k.stop(); } catch (e) {} window.__u4kOpts = {}; window.__u4kWeights = ${readFileSync(args[0], 'utf8')}; return 1; })()`);
  out = await evaluate(readFileSync(join(here, 'u4knet.js'), 'utf8'));
} else if (cmd === 'eval') out = await evaluate(args[0]);
else if (cmd === 'shot') {
  const [x, y, w, h] = args.slice(1).map(Number);
  const p = { format: 'png', captureBeyondViewport: false };
  if (w) p.clip = { x, y, width: w, height: h, scale: 1 };
  const r = await send('Page.captureScreenshot', p);
  if (r.error) out = r.error; else { writeFileSync(args[0], Buffer.from(r.result.data, 'base64')); out = 'saved ' + args[0]; }
} else if (cmd === 'key') {
  const k = args[0], code = 'Key' + k.toUpperCase();
  for (const type of ['keyDown', 'char', 'keyUp']) await send('Input.dispatchKeyEvent', { type, key: k, code, text: type === 'keyUp' ? undefined : k, windowsVirtualKeyCode: k.toUpperCase().charCodeAt(0) });
  out = 'pressed ' + k;
} else out = 'unknown command';
console.log(typeof out === 'string' ? out : JSON.stringify(out, null, 1));
ws.close(); process.exit(0);
