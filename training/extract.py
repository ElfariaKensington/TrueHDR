"""Fast multi-scale aligned crop extractor from data/src/hr401.mp4 (3840x2160).
Decodes each 3-frame 4K clip once, mixes raw 3840x2160 with PIL Lanczos-3 2592x1440 Nyquist masters,
and encodes aligned yuv420p temporal streams across scales S in {6, 4, 3, 2}.

  python3 extract.py --clips 56 --val-clips 12 --crops 6 --workers 8
"""
import argparse, json, os, random, subprocess, time
import numpy as np
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
from ffgrab import frames, FPS_N, FPS_D, VF

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, 'data')
HR_SRC = os.path.join(D, 'src', 'hr401.mp4')
# Extra sharp 4K sources (yt-dlp -f 401 / 2160p): data/src/extra/*.mp4|*.webm. Clips are spread evenly across sources.
EXTRA_DIR = os.path.join(D, 'src', 'extra')


def hr_sources():
    out = [HR_SRC]
    if os.path.isdir(EXTRA_DIR):
        out += sorted(os.path.join(EXTRA_DIR, f) for f in os.listdir(EXTRA_DIR)
                      if f.endswith(('.mp4', '.webm')) and not f.endswith('.part'))
    return out
P_FOR = {6: 40, 4: 48, 3: 56, 2: 64}  # LR crop size per scale (HR = P*S)
MASTER_SCALE = {6: (0.75, 1.0), 4: (0.6, 0.8), 3: (0.5, 0.67), 2: (0.42, 0.56)}  # HR master = 4K x f

# Per codec CRF ranges matched to YouTube's own streams (calibrate_codecs.py: PSNR of YouTube's 360p..1440p AV1 vs the
# clean downscale of the same 4K frame). Codec mix per clip: AV1 45%, VP9 30%, x264 25% (YouTube serves AV1 / VP9).
CRF_RANGES = {
    'av1': {6: (43, 55), 4: (44, 55), 3: (41, 53), 2: (34, 48)},
    'vp9': {6: (43, 55), 4: (43, 55), 3: (41, 53), 2: (35, 49)},
    'x264': {6: (26, 34), 4: (26, 34), 3: (24, 32), 2: (20, 30)},
}
CODEC_P = (('av1', 0.45), ('vp9', 0.30), ('x264', 0.25))
VENC = {
    'av1': lambda crf: ['-c:v', 'libsvtav1', '-preset', '10', '-crf', str(crf), '-svtav1-params', 'lp=1'],
    'vp9': lambda crf: ['-c:v', 'libvpx-vp9', '-deadline', 'realtime', '-cpu-used', '8', '-crf', str(crf), '-b:v', '0', '-threads', '1'],
    'x264': lambda crf: ['-c:v', 'libx264', '-preset', 'ultrafast', '-crf', str(crf), '-threads', '1'],
}


def resize_pil_seq(seq, w, h):
    return np.stack([np.asarray(Image.fromarray(f).resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8) for f in seq])


def encode_decode_lr(hr_seq, lw, lh, crf, flags, codec='x264'):
    _, sh, sw, _ = hr_seq.shape
    enc = subprocess.Popen(
        ['ffmpeg', '-v', 'error', '-threads', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{sw}x{sh}', '-r', '30000/1001',
         '-i', '-', '-vf', f'scale={lw}:{lh}:flags={flags},scale=out_color_matrix=bt709:out_range=tv',
         *VENC[codec](crf), '-pix_fmt', 'yuv420p',
         '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', '-f', 'matroska', '-'],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    h264_bytes, _ = enc.communicate(hr_seq.tobytes())
    if enc.returncode != 0 or not h264_bytes:
        return None
    dec = subprocess.run(
        ['ffmpeg', '-v', 'error', '-threads', '1', '-f', 'matroska', '-i', '-', '-vf', VF['709'], '-f', 'rawvideo', '-'],
        input=h264_bytes, capture_output=True
    )
    if dec.returncode != 0:
        return None
    return np.frombuffer(dec.stdout, np.uint8).reshape(-1, lh, lw, 3)


def process_clip(args):
    idx, src, f0, scales, crops_per_frame, is_val, seed = args
    if isinstance(src, tuple):  # pristine still pair (Netflix/Xiph): two consecutive 3840x2160 PNG frames
        n_frames = 2
        crops_per_frame *= 2
        try:
            raw4k = np.stack([np.asarray(Image.open(p).convert('RGB'), dtype=np.uint8) for p in src])
        except Exception:
            return idx, is_val, None
    else:
        n_frames = 2 if is_val else 3
        try:
            raw4k = frames(src, f0, n_frames, 3840, 2160, threads=2)
        except Exception:
            return idx, is_val, None
    if len(raw4k) != n_frames:
        return idx, is_val, None

    rng = np.random.default_rng(seed)

    out = {}
    for S in scales:
        P = P_FOR[S]
        # Crisp HR: YouTube's 4K stream carries little detail at 4K pixel scale (bicubic 1080p->4K already has ~96% of
        # its edge energy), so a raw-4K target teaches "4K = soft". Downscale the master so every HR pixel is detailed.
        lo_f, hi_f = MASTER_SCALE[S]
        f = (lo_f + hi_f) / 2 if is_val else float(rng.uniform(lo_f, hi_f))
        lw, lh = max(P + 8, int(round(3840 * f / S / 2)) * 2), max(P + 8, int(round(2160 * f / S / 2)) * 2)
        mw, mh = lw * S, lh * S
        master = raw4k if (mw, mh) == (3840, 2160) else resize_pil_seq(raw4k, mw, mh)
        u = rng.random()
        codec = 'av1' if is_val else ('av1' if u < CODEC_P[0][1] else 'vp9' if u < CODEC_P[0][1] + CODEC_P[1][1] else 'x264')
        lo, hi = CRF_RANGES[codec][S]
        crf = int((lo + hi) // 2 if is_val else rng.integers(lo, hi + 1))
        flags = 'bicubic' if is_val else ['bicubic', 'bilinear', 'area', 'lanczos'][int(rng.integers(4))]
        lr = encode_decode_lr(master, lw, lh, crf, flags, codec)
        if lr is None or len(lr) != n_frames:
            continue
        if is_val:
            vp = min(160, lh - 8, lw - 8)
            best_yx, best_g = (lh // 2 - vp // 2, lw // 2 - vp // 2), -1.0
            for gy in (lh // 4, lh // 2 - vp // 2, (3 * lh) // 4 - vp):
                for gx in (lw // 4, lw // 2 - vp // 2, (3 * lw) // 4 - vp):
                    yy, xx = max(0, min(lh - vp, gy)), max(0, min(lw - vp, gx))
                    g = float(np.abs(np.diff(master[1, yy * S:(yy + vp) * S:S, xx * S:(xx + vp) * S:S].astype(np.int16), axis=1)).mean())
                    if g > best_g:
                        best_g, best_yx = g, (yy, xx)
            vy, vx = best_yx
            v_lr = np.concatenate([lr[1, vy:vy + vp, vx:vx + vp], lr[0, vy:vy + vp, vx:vx + vp]], 2)
            v_hr = master[1, vy * S:(vy + vp) * S, vx * S:(vx + vp) * S]
            out[S] = (v_lr[None], v_hr[None])
        else:
            L, H = [], []
            for j in range(n_frames - 1):
                cur, prv, h = lr[j + 1], lr[j], master[j + 1]
                cand = [(int(rng.integers(0, lh - P)), int(rng.integers(0, lw - P))) for _ in range(5 * crops_per_frame)]
                score = lambda yx: (
                    np.abs(np.diff(h[yx[0] * S:(yx[0] + P) * S:S, yx[1] * S:(yx[1] + P) * S:S].astype(np.int16), axis=1)).mean()
                    + np.abs(np.diff(h[yx[0] * S:(yx[0] + P) * S:S, yx[1] * S:(yx[1] + P) * S:S].astype(np.int16), axis=0)).mean()
                )
                cand.sort(key=score, reverse=True)
                n_det = max(1, (3 * crops_per_frame) // 4)
                pick = cand[:n_det] + cand[-(crops_per_frame - n_det):] if crops_per_frame > n_det else cand[:crops_per_frame]
                for y, x in pick:
                    L.append(np.concatenate([cur[y:y + P, x:x + P], prv[y:y + P, x:x + P]], 2))
                    H.append(h[y * S:(y + P) * S, x * S:(x + P) * S])
            if L:
                out[S] = (np.stack(L), np.stack(H))
    return idx, is_val, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scales', default='6,4,3,2')
    ap.add_argument('--xiph-frac', type=float, default=0.4)
    ap.add_argument('--clips', type=int, default=56)
    ap.add_argument('--val-clips', type=int, default=12)
    ap.add_argument('--crops', type=int, default=6)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    scales = [int(x) for x in a.scales.split(',')]

    # 2160p SDR only: HDR (PQ/HLG) sources would be decoded with the SDR bt709 grabber -> wrong colors (no zscale here)
    probe = lambda p: os.popen(f'ffprobe -v error -select_streams v:0 -show_entries stream=height,color_transfer -of csv=p=0 "{p}"').read().strip()
    srcs = [p for p in hr_sources() if probe(p).startswith('2160') and 'smpte2084' not in probe(p) and 'arib-std-b67' not in probe(p)]
    durs = [float(os.popen(f'ffprobe -v error -show_entries format=duration -of csv=p=0 "{p}"').read()) for p in srcs]
    print('sources:', [(os.path.basename(p), round(d)) for p, d in zip(srcs, durs)], flush=True)
    total = a.clips + a.val_clips
    rng = random.Random(42)
    # clip k -> source k % n; position spread over that source (frame index in 29.97 fps units = a seek time)
    n_src = len(srcs)
    per = [len(range(j, total, n_src)) for j in range(n_src)]
    starts = []
    for k in range(total):
        j, m = k % n_src, k // n_src
        d = durs[j]
        starts.append((srcs[j], round((min(25, d * 0.05) + (d - 2 * min(25, d * 0.05)) * (m + rng.random()) / per[j]) * FPS_N / FPS_D)))
    # Pristine pairs (data/src/xiph/<scene>/<k>_a.png + _b.png): XIPH_FRAC of all clips, cycling through the pairs.
    xdir = os.path.join(D, 'src', 'xiph')
    pairs = []
    if os.path.isdir(xdir):
        for sc in sorted(os.listdir(xdir)):
            fs = sorted(f for f in os.listdir(os.path.join(xdir, sc)) if f.endswith('_a.png'))
            pairs += [(os.path.join(xdir, sc, f), os.path.join(xdir, sc, f[:-6] + '_b.png')) for f in fs]
    if pairs:
        prng = random.Random(7)
        prng.shuffle(pairs)
        n_x = int(round(total * a.xiph_frac))
        xi = list(range(0, total, max(1, round(total / max(n_x, 1)))))[:n_x]
        for j, ti in enumerate(xi):
            starts[ti] = (pairs[j % len(pairs)], 0)
        print(f'xiph pairs: {len(pairs)} -> {len(xi)} clips', flush=True)
    step = max(1, total // a.val_clips)
    val_set = set(list(range(step // 2, total, step))[:a.val_clips])

    max_train = a.clips * 2 * a.crops
    memmaps, counts, vals = {}, {S: 0 for S in scales}, {S: ([], []) for S in scales}
    for S in scales:
        P = P_FOR[S]
        od = os.path.join(D, f'crops_s{S}')
        os.makedirs(od, exist_ok=True)
        lrm = np.lib.format.open_memmap(os.path.join(od, 'lr.npy'), 'w+', np.uint8, (max_train, P, P, 6))
        hrm = np.lib.format.open_memmap(os.path.join(od, 'hr.npy'), 'w+', np.uint8, (max_train, P * S, P * S, 3))
        memmaps[S] = (od, lrm, hrm)

    tasks = [(i, src, f0, scales, a.crops, i in val_set, 10000 + i) for i, (src, f0) in enumerate(starts)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for done, (_, is_val, res) in enumerate(ex.map(process_clip, tasks), 1):
            if not res:
                continue
            for S, (la, ha) in res.items():
                if is_val:
                    vals[S][0].append(la[0])
                    vals[S][1].append(ha[0])
                else:
                    _, lrm, hrm = memmaps[S]
                    m = counts[S]
                    end = min(m + len(la), max_train)
                    if end > m:
                        lrm[m:end] = la[:end - m]
                        hrm[m:end] = ha[:end - m]
                        counts[S] = end
            if done % 17 == 0 or done == total:
                v_cnt = {s: len(vals[s][0]) for s in scales}
                print(f'extract {done}/{total} crops={counts} val={v_cnt} {time.time() - t0:.1f}s', flush=True)

    for S in scales:
        P = P_FOR[S]
        od, lrm, hrm = memmaps[S]
        lrm.flush()
        hrm.flush()
        np.save(os.path.join(od, 'val_lr.npy'), np.stack(vals[S][0]))
        np.save(os.path.join(od, 'val_hr.npy'), np.stack(vals[S][1]))
        json.dump({'scale': S, 'count': counts[S], 'val_count': len(vals[S][0]), 'P': P}, open(os.path.join(od, 'meta.json'), 'w'))
        print(f'[s{S}] saved train={counts[S]} val={len(vals[S][0])}', flush=True)


if __name__ == '__main__':
    main()
