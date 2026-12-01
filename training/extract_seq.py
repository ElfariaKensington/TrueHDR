"""T-frame sequence crops for the recurrent u4k-net (same crop window in every frame; LR = the whole clip encoded with
the YouTube-calibrated codec mix, so inter-frame compression is realistic).

  python3 extract_seq.py --clips 700 --val-clips 24 --crops 8 --T 5 --workers 12
  -> data/seq_s{S}/{lr,hr}.npy  [N, T, P, P, 3] / [N, T, P*S, P*S, 3]   (+ val_lr / val_hr, meta.json)
Sources: 2160p SDR videos (extract.hr_sources) + Netflix consecutive runs (data/src/xiph_seq, fetch_xiph.py --runs).
"""
import argparse, json, os, random, time
import numpy as np
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
import extract as E
from ffgrab import frames, FPS_N, FPS_D

D = E.D
P_FOR = E.P_FOR


def load_clip(src, f0, T):
    if isinstance(src, tuple):
        return np.stack([np.asarray(Image.open(p).convert('RGB'), dtype=np.uint8) for p in src[:T]])
    return frames(src, f0, T, 3840, 2160, threads=2)


def process(args):
    idx, src, f0, T, scales, crops, is_val, seed = args
    try:
        raw = load_clip(src, f0, T)
    except Exception:
        return idx, is_val, None
    if len(raw) != T:
        return idx, is_val, None
    rng = np.random.default_rng(seed)
    out = {}
    for S in scales:
        P = 48 if is_val else P_FOR[S]
        lo_f, hi_f = E.MASTER_SCALE[S]
        f = (lo_f + hi_f) / 2 if is_val else float(rng.uniform(lo_f, hi_f))
        lw, lh = max(P + 8, int(round(3840 * f / S / 2)) * 2), max(P + 8, int(round(2160 * f / S / 2)) * 2)
        mw, mh = lw * S, lh * S
        master = raw if (mw, mh) == (3840, 2160) else E.resize_pil_seq(raw, mw, mh)
        u = rng.random()
        codec = 'av1' if is_val else ('av1' if u < 0.45 else 'vp9' if u < 0.75 else 'x264')
        lo, hi = E.CRF_RANGES[codec][S]
        crf = int((lo + hi) // 2 if is_val else rng.integers(lo, hi + 1))
        flags = 'bicubic' if is_val else ['bicubic', 'bilinear', 'area', 'lanczos'][int(rng.integers(4))]
        lr = E.encode_decode_lr(master, lw, lh, crf, flags, codec)
        if lr is None or len(lr) != T:
            continue
        n = 1 if is_val else crops
        cand = [(int(rng.integers(0, lh - P)), int(rng.integers(0, lw - P))) for _ in range(4 * n)]
        mid = master[T // 2]
        score = lambda yx: np.abs(np.diff(mid[yx[0] * S:(yx[0] + P) * S:S, yx[1] * S:(yx[1] + P) * S:S].astype(np.int16), axis=1)).mean()
        cand.sort(key=score, reverse=True)
        pick = cand[:max(1, 3 * n // 4)] + cand[-(n - max(1, 3 * n // 4)):] if n > 1 else cand[:1]
        L = np.stack([lr[:, y:y + P, x:x + P] for y, x in pick])
        H = np.stack([master[:, y * S:(y + P) * S, x * S:(x + P) * S] for y, x in pick])
        out[S] = (L, H)
    return idx, is_val, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scales', default='6,4,3,2')
    ap.add_argument('--clips', type=int, default=700)
    ap.add_argument('--val-clips', type=int, default=24)
    ap.add_argument('--crops', type=int, default=8)
    ap.add_argument('--T', type=int, default=5)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--xiph-frac', type=float, default=0.3)
    a = ap.parse_args()
    scales = [int(x) for x in a.scales.split(',')]
    T = a.T
    probe = lambda p: os.popen(f'ffprobe -v error -select_streams v:0 -show_entries stream=height,color_transfer -of csv=p=0 "{p}"').read().strip()
    vids = [p for p in E.hr_sources() if probe(p).startswith('2160') and 'smpte2084' not in probe(p) and 'arib-std-b67' not in probe(p)]
    durs = [float(os.popen(f'ffprobe -v error -show_entries format=duration -of csv=p=0 "{p}"').read()) for p in vids]
    runs = []
    xd = os.path.join(D, 'src', 'xiph_seq')
    if os.path.isdir(xd):
        for sc in sorted(os.listdir(xd)):
            ks = sorted({f.split('_')[0] for f in os.listdir(os.path.join(xd, sc)) if f.endswith('.png')})
            for k in ks:
                fs = tuple(os.path.join(xd, sc, f'{k}_{j}.png') for j in range(T))
                if all(os.path.exists(p) for p in fs):
                    runs.append(fs)
    total = a.clips + a.val_clips
    rng = random.Random(11)
    n_x = int(round(total * a.xiph_frac)) if runs else 0
    specs = []
    for k in range(total - n_x):
        j = k % len(vids)
        d = durs[j]
        t = 25 + (d - 50) * rng.random()
        specs.append((vids[j], round(t * FPS_N / FPS_D)))
    for k in range(n_x):
        specs.append((runs[k % len(runs)], 0))
    rng.shuffle(specs)
    print(f'videos {[os.path.basename(v) for v in vids]} netflix runs {len(runs)} -> {n_x} clips', flush=True)
    step = max(1, total // a.val_clips)
    val_set = set(list(range(step // 2, total, step))[:a.val_clips])
    max_train = a.clips * a.crops
    mm, counts, vals = {}, {S: 0 for S in scales}, {S: ([], []) for S in scales}
    for S in scales:
        od = os.path.join(D, f'seq_s{S}')
        os.makedirs(od, exist_ok=True)
        P = P_FOR[S]
        mm[S] = (od, np.lib.format.open_memmap(os.path.join(od, 'lr.npy'), 'w+', np.uint8, (max_train, T, P, P, 3)),
                 np.lib.format.open_memmap(os.path.join(od, 'hr.npy'), 'w+', np.uint8, (max_train, T, P * S, P * S, 3)))
    tasks = [(i, src, f0, T, scales, a.crops, i in val_set, 20000 + i) for i, (src, f0) in enumerate(specs)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for done, (_, is_val, res) in enumerate(ex.map(process, tasks), 1):
            for S, (L, H) in (res or {}).items():
                if is_val:
                    vals[S][0].append(L[0]); vals[S][1].append(H[0])
                else:
                    _, lm, hm = mm[S]
                    m = counts[S]; e = min(m + len(L), max_train)
                    if e > m:
                        lm[m:e] = L[:e - m]; hm[m:e] = H[:e - m]; counts[S] = e
            if done % 25 == 0 or done == total:
                print(f'seq {done}/{total} crops={counts} val={ {s: len(vals[s][0]) for s in scales} } {time.time() - t0:.0f}s', flush=True)
    for S in scales:
        od, lm, hm = mm[S]
        lm.flush(); hm.flush()
        np.save(os.path.join(od, 'val_lr.npy'), np.stack(vals[S][0]))
        np.save(os.path.join(od, 'val_hr.npy'), np.stack(vals[S][1]))
        json.dump({'scale': S, 'count': counts[S], 'val_count': len(vals[S][0]), 'T': T, 'P': P_FOR[S]}, open(os.path.join(od, 'meta.json'), 'w'))
        print(f'[seq s{S}] train={counts[S]} val={len(vals[S][0])}', flush=True)


if __name__ == '__main__':
    main()
