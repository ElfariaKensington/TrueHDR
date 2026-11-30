# TrueHDR for Safari

True hardware **Extended Dynamic Range (EDR / HDR)** inverse tone-mapping for YouTube and web videos in Safari on macOS.

Instead of applying SDR contrast/saturation CSS filters, **TrueHDR** intercepts video frames via WebGPU (`device.importExternalTexture`) and renders into an unclamped IEEE 754 **`rgba16float`** swapchain configured with **Display P3** color space and **`toneMapping: { mode: 'extended' }`**, driving macOS Core Animation EDR headroom past SDR white (`> 1.0`) on Liquid Retina XDR and HDR displays.

## How It Works
1. **True Float16 EDR Pipeline (`extension/hdr-engine.js`)**:
   - **Pass 1 (GPU Scene Analyzer)**: Downsamples each video frame to `32×18` and updates a `1×1` temporal EMA state texture entirely on the GPU (zero CPU readback), measuring Average Picture Level (APL) and checking whether the incoming video is already native HDR (PQ/HLG).
   - **Pass 2 (Inverse Tone Mapping + Display P3)**: Anchors skin tones and midtones near SDR reference, smoothly expands compressed highlights above the knee up to `8.0×` SDR white into hardware EDR headroom, isolates local specular highlights (sparks, streetlamps, reflections, neon), converts Rec.709 → Display P3 with controlled wide-gamut saturation, and applies triangular-PDF dithering to remove 8-bit YouTube banding.
   - **White-Screen Guard**: Automatically attenuates peak EDR boost on bright full-screen slides/pages so text and white backgrounds stay comfortable.
   - **Native HDR Auto-Bypass**: Detects native PQ/HLG video frames via `VideoFrame.colorSpace.transfer` (and pixel peaks `> 1.03`) and passes them through untouched.
2. **AI Super-Resolution (`extension/sr-runtime.js`, `extension/sr-models.js`)**:
   - **u4k-net**, a custom temporal x6 CNN (current + previous frame) in WebGPU compute shaders, turns ~360p sources
     into 3840×2160. It was trained on real YouTube pairs (the AV1 360p stream against the same video's 2160p stream),
     with an adversarial texture stage and a loss that prevents sub-pixel grid artifacts.
   - **Quality** adds a 4K-resolution refinement stage (~25 ms/frame on M1 Pro); **Fast** skips it (~15 ms).
     Larger sources use the spatial EASU/RCAS path. Contract: `docs/SR_SPEC.md`; training: `training/README.md`.
3. **YouTube & Web Player Integration**:
   - Attaches seamlessly inside `.html5-video-container` (below player controls, subtitles, and menus) and automatically tracks Theater Mode, Fullscreen, Shorts, and `object-fit` letterboxing.
   - Only renders when new video frames arrive (`requestVideoFrameCallback`), using `0%` GPU when paused.

## Keyboard Shortcuts
- `⌥M` (**Option + M**): Toggle TrueHDR master switch on/off
- `⌥H` (**Option + H**): Toggle HDR tone-mapping on/off
- `⌥U` (**Option + U**): Toggle AI upscaling on/off
- `⌥S` (**Option + S**): Toggle Split-Screen comparison (`SDR | EDR`)
- `⌥I` (**Option + I**): Toggle HDR for images & GIFs

## HDR for Images & GIFs (opt-in)
Enable **HDR for images & GIFs** in the popup (or `⌥I`) to run the same EDR tone pipeline on `<img>` elements: photos, transparent PNGs, and animated GIF / APNG / WebP / AVIF (re-sampled at up to 30 fps).
- Only images at least 96×64 CSS px that are on screen get an overlay. The 10 largest are processed, within a 16 MP GPU pixel budget, and at most 4 animate at once. Static images render once per layout or settings change.
- Images that fade, transform, or are filtered show the original until they settle. `object-fit` / `object-position` and clipping by `overflow` ancestors are respected.
- Cross-origin images are first re-requested with CORS. If the server refuses CORS, the background page fetches the image bytes without cookies, only for public http(s) hosts, only for `image/*` responses up to 24 MB, and only for URLs the page actually displays. Pixels that become readable this way are also readable by the page itself, which is why private hosts and credentials are excluded.

## Installing & Enabling in Safari
1. Launch the signed app at `build/Build/Products/Release/TrueHDR.app` once.
2. Open **Safari → Settings → Extensions**, enable **TrueHDR**, and grant website access (**Always Allow on Every Website** or per-site for `youtube.com`).
3. Play any SDR YouTube video on your XDR/HDR display and click the **TrueHDR** toolbar button to adjust presets, peak brightness, AI upscaling, and split-screen comparison!

*(Note: If you ever rebuild and Safari still doesn't list a locally dev-signed extension depending on Safari's unsigned/dev policy, enable **Safari → Settings → Advanced → Show features for web developers** and **Develop → Allow Unsigned Extensions**.)*
