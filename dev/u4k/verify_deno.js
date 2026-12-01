// Headless WebGPU parity + resolution dispatch + GPU latency verifier for TrueHDR multi-scale u4k-net
import { Buffer } from 'node:buffer';
import { PNG } from 'npm:pngjs@7.0.0';

const ROOT = new URL('../../', import.meta.url).pathname;
const MODELS = Deno.env.get('U4K_MODELS') || `${ROOT}extension/sr-models.js`;
const REF = Deno.env.get('U4K_REF') || `${ROOT}training/runs/v5final/ref`;
(0, eval)(await Deno.readTextFile(MODELS));
(0, eval)(await Deno.readTextFile(`${ROOT}extension/sr-runtime.js`));

const ad = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
const device = await ad.requestDevice({
  requiredFeatures: ['shader-f16', 'timestamp-query'].filter((f) => ad.features.has(f)),
  requiredLimits: {
    maxTextureDimension2D: ad.limits.maxTextureDimension2D,
    maxStorageBufferBindingSize: ad.limits.maxStorageBufferBindingSize,
    maxBufferSize: ad.limits.maxBufferSize
  }
});

const readPng = (p) => PNG.sync.read(Buffer.from(Deno.readFileSync(p)));
const uploadPng = (png) => {
  const tex = device.createTexture({
    size: [png.width, png.height],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST
  });
  device.queue.writeTexture({ texture: tex }, png.data, { bytesPerRow: png.width * 4, rowsPerImage: png.height }, [png.width, png.height]);
  return tex;
};
const half = (h) => {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
  if (!e) return s * m * 2 ** -24;
  return s * (1 + m / 1024) * 2 ** (e - 15);
};

let fails = 0;
console.log('=== 1. PyTorch vs WebGPU f16/f32 Parity ===');
for (const band of ['s6', 's4', 's3', 's2', 's2h']) {
  for (const tier of ['quality', 'fast']) {
    const pv = readPng(`${REF}/${band}_${tier}_prv.png`);
    const cu = readPng(`${REF}/${band}_${tier}_cur.png`);
    const tp = uploadPng(pv), tc = uploadPng(cu);
    const ref = readPng(`${REF}/${band}_${tier}_ref.png`);
    for (const f16 of [true, false]) {
      const up = await globalThis.__TRUEHDR_SR__.create(device, { modelId: `u4k-${band}-${tier}`, useF16: f16 });
      const enc = device.createCommandEncoder();
      up.encode(enc, tp.createView(), cu.width, cu.height);
      const r = up.encode(enc, tc.createView(), cu.width, cu.height);
      const bpr = Math.ceil((r.width * 8) / 256) * 256;
      const rbuf = device.createBuffer({ size: bpr * r.height, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      enc.copyTextureToBuffer({ texture: r.texture }, { buffer: rbuf, bytesPerRow: bpr }, [r.width, r.height]);
      device.queue.submit([enc.finish()]);
      await rbuf.mapAsync(GPUMapMode.READ);
      const hv = new Uint16Array(rbuf.getMappedRange()), rowU16 = bpr / 2;
      let mx = 0, se = 0, n = 0;
      for (let y = 0; y < r.height; y++) {
        for (let x = 0; x < r.width; x++) {
          for (let c = 0; c < 3; c++) {
            const v = Math.round(Math.min(1, Math.max(0, half(hv[y * rowU16 + x * 4 + c]))) * 255);
            const d = Math.abs(v - ref.data[(y * r.width + x) * 4 + c]);
            if (d > mx) mx = d;
            se += d * d; n++;
          }
        }
      }
      rbuf.unmap(); rbuf.destroy(); up.destroy();
      const psnr = (10 * Math.log10(65025 / Math.max(se / n, 1e-9))).toFixed(1);
      const ok = mx <= 2;
      if (!ok) fails++;
      console.log(`${ok ? 'PASS' : 'FAIL'} ${band}-${tier.padEnd(7)} ${f16 ? 'f16' : 'f32'} ${r.width}x${r.height} maxErr=${mx}/255 psnr=${psnr}dB`);
    }
    tp.destroy(); tc.destroy();
  }
}

console.log('\n=== 2. Dynamic Resolution Dispatch & M1 Pro GPU Timing ===');
for (const tier of ['quality', 'fast']) {
  const up = await globalThis.__TRUEHDR_SR__.create(device, { modelId: `u4k-${tier}`, useF16: true });
  for (const [w, h] of [[640, 360], [854, 480], [1280, 720], [1920, 1080], [2560, 1440]]) {
    const t0Tex = device.createTexture({ size: [w, h], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING });
    const t1Tex = device.createTexture({ size: [w, h], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING });
    const v0 = t0Tex.createView(), v1 = t1Tex.createView();
    for (let i = 0; i < 3; i++) { const e = device.createCommandEncoder(); up.encode(e, i & 1 ? v1 : v0, w, h); device.queue.submit([e.finish()]); }
    await device.queue.onSubmittedWorkDone();
    const qs = device.createQuerySet({ type: 'timestamp', count: 2 });
    const qRes = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const qRd = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const times = [];
    let outW = 0, outH = 0;
    for (let i = 0; i < 8; i++) {
      const e = device.createCommandEncoder();
      const tsP = e.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0 } }); tsP.end();
      const r = up.encode(e, i & 1 ? v1 : v0, w, h);
      outW = r.width; outH = r.height;
      const teP = e.beginComputePass({ timestampWrites: { querySet: qs, endOfPassWriteIndex: 1 } }); teP.end();
      e.resolveQuerySet(qs, 0, 2, qRes, 0); e.copyBufferToBuffer(qRes, 0, qRd, 0, 16);
      device.queue.submit([e.finish()]);
      await qRd.mapAsync(GPUMapMode.READ);
      const a = new BigInt64Array(qRd.getMappedRange());
      times.push(Number(a[1] - a[0]) / 1e6);
      qRd.unmap();
    }
    // Wall clock over 12 back-to-back frames (timestamp queries on empty passes read 0 on some backends).
    const tw0 = performance.now();
    for (let i = 0; i < 12; i++) { const e = device.createCommandEncoder(); up.encode(e, i & 1 ? v1 : v0, w, h); device.queue.submit([e.finish()]); }
    await device.queue.onSubmittedWorkDone();
    const wall = (performance.now() - tw0) / 12;
    if (times[0] <= 0) times.fill(wall);
    times.sort((a, b) => a - b);
    console.log(`${tier.padEnd(7)} ${`${w}x${h}`.padEnd(10)} -> ${`${outW}x${outH}`.padEnd(10)} band=${up.activeBand.padEnd(16)} min=${times[0].toFixed(2)}ms med=${times[4].toFixed(2)}ms`);
    t0Tex.destroy(); t1Tex.destroy(); qs.destroy(); qRes.destroy(); qRd.destroy();
  }
  up.destroy();
}
Deno.exit(fails ? 1 : 0);
