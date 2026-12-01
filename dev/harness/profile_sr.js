// Live-pipeline cost split for AI upscaling (360p..1440p source -> 3840x2160 canvas), real SR runtime + weights.
//   deno run --unstable-webgpu -A dev/harness/profile_sr.js
// Rows: full frame (HDR compute + decode + SR + final 4K pass), SR alone, spatial mode (same frame without SR),
// final-only (finalSR pass alone). Wall clock over N back-to-back frames (timestamp queries read 0 under wgpu).
import { getDevice, makeSourceTexture, uploadFrame, makeTarget, NewPipeline, PRESETS, table, fmt, ROOT } from './lib.js';

(0, eval)(await Deno.readTextFile(`${ROOT}extension/sr-models.js`));
(0, eval)(await Deno.readTextFile(`${ROOT}extension/sr-runtime.js`));
const { device } = await getDevice();
const P = await NewPipeline.create(device);
const N = 16;
const OUT_W = 3840, OUT_H = 2160;
const target = makeTarget(device, OUT_W, OUT_H);
const rows = [];
const wall = async (fn) => {
  for (let i = 0; i < 3; i++) { const e = device.createCommandEncoder(); fn(e, i); device.queue.submit([e.finish()]); }
  await device.queue.onSubmittedWorkDone();
  const t0 = performance.now();
  for (let i = 0; i < N; i++) { const e = device.createCommandEncoder(); fn(e, i); device.queue.submit([e.finish()]); }
  await device.queue.onSubmittedWorkDone();
  return (performance.now() - t0) / N;
};
for (const [w, h] of [[640, 360], [854, 480], [1280, 720], [1920, 1080], [2560, 1440]]) {
  const src = makeSourceTexture(device, w, h);
  const px = new Uint8Array(w * h * 4);
  for (let i = 0; i < px.length; i++) px[i] = (i * 2654435761) >>> 24;
  uploadFrame(device, src, px);
  const base = { srcW: w, srcH: h, rect: [0, 0, 1, 1], outW: OUT_W, outH: OUT_H, s: { ...PRESETS.vivid, upscaleSharpness: 0.5 } };
  for (const tier of ['quality', 'fast']) {
    const sr = await globalThis.__TRUEHDR_SR__.create(device, { modelId: `u4k-${tier}`, useF16: device.features.has('shader-f16') });
    const full = await wall((e) => P.encode(e, src.view, target.view, { ...base, mode: 'sr', sr: [sr] }));
    P.r.ensureDecoded();
    const srOnly = await wall((e) => sr.encode(e, P.r.decView, w, h));
    const spatial = await wall((e) => P.encode(e, src.view, target.view, { ...base, mode: 'spatial' }));
    const noHdr = await wall((e) => P.encode(e, src.view, target.view, { ...base, s: { ...base.s, hdr: false }, mode: 'sr', sr: [sr] }));
    rows.push({ source: `${w}x${h}`, tier, band: sr.activeBand, 'full ms': fmt(full, 1), 'SR ms': fmt(srOnly, 1),
      'spatial ms': fmt(spatial, 1), 'full no-HDR ms': fmt(noHdr, 1) });
    sr.destroy();
  }
}
table(rows, ['source', 'tier', 'band', 'full ms', 'SR ms', 'spatial ms', 'full no-HDR ms']);
