"""Temporal stability: on consecutive frames, compare each model's frame-to-frame change with the real 2160p's.
   python3 flicker.py name1,name2 [k ...]   (k = held-out frame ids from data/npy/good.json; default 4 of them)
Reports mean |out_t - out_t-1| (8-bit levels) on high-pass detail, and the ratio to real 4K (>>1 = invented texture flickers)."""
import sys, json, math, numpy as np, torch, torch.nn.functional as F
import train as T
from ffgrab import frames

names = sys.argv[1].split(','); nets = {n: T.load_net(n) for n in names}
ks = [int(x) for x in sys.argv[2:]] or [g['k'] for g in json.load(open('data/npy/good.json')) if g['val']][::8]
hp = lambda t: t - F.avg_pool2d(F.pad(t, (3, 3, 3, 3), mode='replicate'), 7, 1)
res = {n: [] for n in ['bicubic', 'real4k', *names]}
with torch.no_grad():
    for k in ks:
        f = math.floor((k + 0.5) / 30 * 30000 / 1001); n = 5
        lr = torch.from_numpy(frames('data/src/lr396.mp4', f - 1, n + 1, 640, 360).copy()).permute(0, 3, 1, 2).float().div(255).to(T.dev)
        hr = torch.from_numpy(frames('data/src/hr401.mp4', f, n, 3840, 2160).copy()).permute(0, 3, 1, 2).float().div(255).to(T.dev)
        outs = {'real4k': hr, 'bicubic': F.interpolate(lr[1:], scale_factor=6, mode='bicubic', align_corners=False).clamp(0, 1)}
        for nm, m in nets.items():
            outs[nm] = torch.cat([m(torch.cat([lr[i + 1:i + 2], lr[i:i + 1]], 1)).clamp(0, 1) for i in range(n)])
        for nm, o in outs.items():
            h = hp(o); res[nm].append(((h[1:] - h[:-1]).abs().mean() * 255).item())
r = {k: round(float(np.mean(v)), 3) for k, v in res.items()}
print('hp temporal diff', r, 'ratio to real', {k: round(v / r['real4k'], 2) for k, v in r.items()})
