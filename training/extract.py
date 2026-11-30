"""Bulk training crops from the downloaded streams (data/src/lr396.mp4 = the AV1 360p Safarium plays, hr401.mp4 = 2160p).
  python3 extract.py [clips=400] [frames_per_clip=6] [crops_per_frame=3] [workers=4]
Writes data/crops/{lr.u8 [M,96,96,6] (cur|prev), hr.u8 [M,576,576,3], meta.json}. Clips near held-out (val) timestamps are skipped."""
import json, math, os, sys, time, random
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from ffgrab import frames, FPS_N, FPS_D

HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, 'data'); OUT = os.path.join(D, 'crops')
P, S = 96, 6


def clip(args):
    i, f0, n, c, seed = args
    lr = frames(os.path.join(D, 'src/lr396.mp4'), f0 - 1, n + 1, 640, 360, threads=2)
    hr = frames(os.path.join(D, 'src/hr401.mp4'), f0, n, 3840, 2160, threads=3)
    if len(lr) != n + 1 or len(hr) != n: return i, None, f'short {len(lr)} {len(hr)}'
    rng = np.random.default_rng(seed); L, H, q = [], [], []
    for j in range(n):
        cur, prv, h = lr[j + 1], lr[j], hr[j]
        d = h.reshape(360, S, 640, S, 3).mean((1, 3))
        ps = lambda a: 10 * math.log10(65025 / max(((d - a.astype(np.float32)) ** 2).mean(), 1e-9))
        a, b = ps(cur), ps(prv)
        q.append(round(a, 2))
        if not (a > 20 and a > b - 0.5): continue
        # bias crops toward detail: sample candidates, keep the highest-gradient ones half the time
        cand = [(rng.integers(0, 360 - P), rng.integers(0, 640 - P)) for _ in range(4 * c)]
        g = lambda yx: np.abs(np.diff(cur[yx[0]:yx[0] + P, yx[1]:yx[1] + P].astype(np.int16), axis=1)).mean()
        cand.sort(key=g, reverse=True); pick = cand[:c // 2 + c % 2] + cand[-(c // 2):] if c > 1 else cand[:1]
        for y, x in pick:
            L.append(np.concatenate([cur[y:y + P, x:x + P], prv[y:y + P, x:x + P]], 2)); H.append(h[y * S:(y + P) * S, x * S:(x + P) * S])
    return i, (np.stack(L), np.stack(H)) if L else None, q


def main():
    N, n, c, W = (int(a) for a in (sys.argv[1:] + ['400', '6', '3', '4'][len(sys.argv) - 1:])[:4])
    os.makedirs(OUT, exist_ok=True)
    dur = float(os.popen(f'ffprobe -v error -show_entries format=duration -of csv=p=0 {D}/src/lr396.mp4').read())
    val_t = [g['k'] / 30 + 0.5 / 30 for g in json.load(open(os.path.join(D, 'npy/good.json'))) if g['val']]
    rng = random.Random(7); starts = []
    while len(starts) < N:
        t = 20 + (dur - 40) * (len(starts) + rng.random()) / N
        if min(abs(t - v) for v in val_t) < 4: t += 8 if t + 8 < dur - 20 else -8
        if min(abs(t - v) for v in val_t) < 4: continue
        starts.append(round(t * FPS_N / FPS_D))
    M = N * n * c
    lrm = np.lib.format.open_memmap(os.path.join(OUT, 'lr.npy'), 'w+', np.uint8, (M, P, P, 6))
    hrm = np.lib.format.open_memmap(os.path.join(OUT, 'hr.npy'), 'w+', np.uint8, (M, P * S, P * S, 3))
    m, t0, dropped = 0, time.time(), 0
    with ProcessPoolExecutor(W) as ex:
        for k, (i, r, q) in enumerate(ex.map(clip, [(i, f, n, c, i) for i, f in enumerate(starts)])):
            if r is None: dropped += n; print('clip', i, 'failed', q, flush=True); continue
            a, b = r; lrm[m:m + len(a)] = a; hrm[m:m + len(b)] = b; m += len(a); dropped += n - len(a) // c
            if k % 20 == 0: print(f'clip {k}/{N} crops {m} dropped_frames {dropped} psnr {q} {time.time() - t0:.0f}s', flush=True)
    lrm.flush(); hrm.flush()
    json.dump({'count': m, 'P': P, 'clips': N, 'per_clip': n, 'crops': c, 'starts': starts}, open(os.path.join(OUT, 'meta.json'), 'w'))
    print('done crops', m, 'dropped frames', dropped, f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
