# TrueHDR AI Super-Resolution — shared contract

Binding for: SR runtime (`extension/sr-runtime.js`), weights (`extension/sr-models.js`), training (`training/`),
and the engine (`extension/hdr-engine.js`).

## Architecture: multi-band temporal u4k-net v4 (x6 / x4 / x3 / x2 -> 4K)
- Input: current and previous decoded frame, nonlinear R'G'B' (values [0,1]), at source resolution.
- Optional 2x2 pixel-unshuffle (`U = 2`, PyTorch channel order `c * 4 + dy * 2 + dx`): the trunk then runs on a
  half-resolution grid (4x the channels and 2x the receptive field per MAC). `U = 1` = trunk at source resolution.
- Trunk: head 3x3 (6U^2 -> C, LeakyReLU 0.125), L x (3x3 C -> C, LeakyReLU 0.125), global skip from head.
- Fused output kernel: 1x1 C -> 3 (U S)^2, pixel shuffle x(U S), added to PyTorch-exact bicubic xS of the current frame
  (`interpolate(mode='bicubic', align_corners=False)`, a = -0.75, clamped indices), written directly to `rgba16float`.
- Bands, picked by source `w * h` (quality / fast; browser ms on M1 Pro, Dawn/Metal, f16):
  - `s6` (<= 280,000 px, 360p): x6, U1, C24 L8 (14 ms) / C20 L4 (6 ms).
  - `s4` (<= 520,000 px, 480p/540p): x4, U1, C24 L6 (17 ms) / C16 L4 (6 ms); engine EASU+RCAS to the display.
  - `s3` (<= 1,100,000 px, 720p): x3, U2, C24 L5 (18 ms) / C20 L4 (11 ms).
  - `s2` (<= 2,800,000 px, 1080p): x2, U2, C16 L5 (16 ms) / C12 L3 (7 ms).
  - `s2h` (<= 5,200,000 px, 1440p): x2 to 5120x2880, U2, C12 L3 (12 ms) / C8 L2 (7 ms); engine Catmull-Rom + RCAS down.
- Keep C <= 24: at C = 32 the conv shader falls off a throughput cliff (C32 L6 ran 96 ms at 360p).

## Training (`training/extract.py`, `training/train_v4.py`)
- Data: `extract.py --scales 6,4,3,2 --clips 800 --val-clips 32 --crops 8` -> `data/crops_s{S}` (~12.8k crops per scale)
  from the 4K master (raw or 1440p Nyquist), downscaled with random filters and x264-encoded at realistic CRF.
  s6 also mixes 30% real YouTube 360p frames aligned to the 4K stream (`data/crops`).
- `train_v4.py all`: per config ~14k supervised iterations (Charbonnier to a halo-clamped detail-boosted target,
  gradient, multi-scale high-pass, sub-pixel grid loss) + 3k PatchGAN iterations for the quality tiers (kept only if
  PSNR stays >= bicubic + 0.25 dB), then `export` (writes `extension/sr-models.js`) and `ref` (parity PNGs).
- v3 (build_all.py) trained ~2k iterations on ~1-2k crops; every band ended within 0.1-0.7 dB of bicubic.

## Runtime API (`globalThis.__TRUEHDR_SR__`, version 3)
```
listModels() -> [{ id: 'u4k-quality' | 'u4k-fast' | 'u4k-<band>-<tier>', label, content: 'any', tier, scale, macsPerPixel, maxSourcePixels }]
scaleFor(w, h, tier, maxDim?) -> 2 | 3 | 4 | 6
async create(device, { modelId, useF16 }) -> SRUpscaler
SRUpscaler {
  modelId, scale, activeBand, fourKStage,
  encode(encoder, inputView, w, h) -> { view, width, height, texture, scale },
  reset(), destroy()
}
```

## Weights file (`extension/sr-models.js`)
Each entry: `{ arch: 'u4k', id: 'u4k-<band>-<tier>', band, tier, C, L, scale, U, macsPerPixel, maxSourcePixels, eval,
tensors: [[name, shape], ...], blob: '<base64 little-endian float16>' }` pushed onto `globalThis.__TRUEHDR_SR_MODELS__`.

## Verification
- `deno run -A --unstable-webgpu dev/u4k/verify_deno.js` (env `U4K_MODELS`, `U4K_REF`) or
  `dev/u4k/runtime-test.html[?models=&ref=&bench=1]` (serve the repo root): WebGPU vs PyTorch reference PNGs
  (`train_v4.py ref`) for every band x tier x f16/f32, pass = max error <= 2/255; then ms/frame per source size.

## Engine GPU budget (`hdr-engine.js` `noteGpuTime`)
- Budget = 0.92 x the video's real frame interval, measured as decoded frames per second of media time
  (`getVideoPlaybackQuality().totalVideoFrames` vs `currentTime`, divided by `playbackRate`). The render loop runs at
  display refresh and Chromium's `currentTime` advances every refresh, so the old rAF-based interval read ~16.7 ms for
  30 fps video and demoted every band to spatial.
- No strikes until the probe has a reading (~1 s) and for 45 frames after any model / source-size change
  (pipeline creation + shader compile measured 57-69 ms on the first frames).
- 3 strikes over budget step quality -> fast -> spatial. Live in Safarium (M1 Pro, idle GPU): 30 fps sources keep
  the quality tier at 360p..1440p; 60 fps sources keep quality at 360p and settle on fast at 720p/1080p/1440p.
- Training on the GPU (MPS) roughly doubles WebGPU times; never benchmark or live-test while training runs.

## Shipped weights (v4final, 2026-12-01)
- Data: 4 SDR 2160p sources (hr401 nature doc + city driving 60 fps, portrait 24 fps, gameplay 60 fps; HDR sources
  excluded), 19.2k crisp crops per scale (`extract.py --clips 1200 --val-clips 48`); flat val samples dropped.
- Selection (`compare_runs.py runs/v4 runs/v4m runs/v4final`): per checkpoint the better of the two runs on the mixed
  val set, then a residual gain k (tail weights x k: out = bicubic + k * residual) baked in when it raises
  PSNR + 6 x sharpness while staying >= bicubic + 0.15 dB and grid <= HR + 0.05. GAN stage = short adversarial
  fine-tune with ESRGAN-style network interpolation; 250 iterations at alpha 1.0 won for every quality tier.
- Mixed-val results (PSNR net/bicubic, edge energy net/bicubic): s2_q 30.48/29.96 0.84/0.74; s2_f 30.19/29.96
  0.87/0.74; s2h_f 30.07/29.96 0.81/0.74; s3_q 28.51/28.34 0.72/0.63; s3_f (k 1.625) 28.50/28.34 0.66/0.63;
  s4_q 27.76/27.50 0.72/0.58; s4_f 27.62/27.50 0.70/0.58; s6_q (k 1.25) 27.05/26.77 0.58/0.50; s6_f 26.94/26.77 0.56/0.50.
- Parity 20/20 PASS (refs `training/runs/v4final/ref`). Live Safarium, 30 fps YouTube: quality tier holds at 360p,
  480p, 720p, 1080p and 1440p.

## v5 runtime changes (2026-12-01)
- Conv kernel: output groups are split across workgroup z so (input groups x output groups) unrolled per tap <= 18
  (`osFor`). Per-pass GPU timestamps in Safarium (`dev/u4k/prof-arch.html`) showed 32 per tap (C32 body, U2 head)
  running 3-5x slower per MAC; with the cap, C32 costs ~2x C24 per layer (linear in MACs). Pixel blocking (PX > 1)
  measured 2-4x slower on M1 Pro and is off (`__U4K_PX_CAP__` dev override).
- Recurrent models (`R: true`): head input = [cur, prev, hidden], hidden = previous frame's trunk features
  (head + body + skip) copied into a dedicated buffer after each frame and cleared on reset / size change.
  f16 only; with f32 the hidden inputs are dropped. Parity: `train_v4.py ref` runs frame 1 = (prev, prev) with zero
  hidden, frame 2 = (cur, prev) with frame 1's features, exactly like the runtime on two consecutive encodes.
- Test pages delete the extension-injected `__TRUEHDR_SR__` first and cache-bust their scripts (the installed TrueHDR
  injects its runtime into every page, including localhost; earlier Safarium benches silently used it).

## v5 data and training
- HR: 19 Netflix lossless 4K scenes from media.xiph.org (`fetch_xiph.py`, HTTP range reads of single frames;
  285 frame pairs + 57 five-frame runs) + 3 SDR 2160p YouTube videos + the original nature doc.
- LR: AV1 (SVT) 45% / VP9 30% / x264 25% at CRFs matched to YouTube's own streams per resolution
  (`calibrate_codecs.py` vs YouTube's 360p..1440p AV1 of the same video).
- Loss adds VGG16 relu1_2/2_2/3_3 L1 (`U4K_PERC_W`, every other step); GAN stage blends supervised and GAN weights
  (alpha 0.25..1.0) and ships the best blend >= bicubic + `U4K_GAN_MARGIN` dB.
- Recurrence (`train_v4.py rec`, 5-frame sequences from `extract_seq.py`): at x2 (1080p) it gained +0.00 dB over the
  non-recurrent net; shipped only where it measurably helps.
