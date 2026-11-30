"""u4k-net: own x6 video super-resolution net, trained on aligned 360p/2160p pairs captured from the video itself.

  python3 train.py prep                      # PNG -> uint8 .npy (memmap), alignment check
  python3 train.py train --C 32 --L 4 --iters 20000 --name c32l4
  python3 train.py gan --name c32l4 --iters 8000      # adversarial texture fine-tune (from <name>.pt)
  python3 train.py eval --name c32l4[_gan]  # held-out PSNR / sharpness vs bicubic
  python3 train.py export --name c32l4_gan  # -> weights_<name>.json for the in-page WebGPU runtime
  python3 train.py ref --name ... --k <frame>  # reference HR output PNG for runtime verification
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from gridmetric import grid

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('U4K_DATA', os.path.join(HERE, 'data'))
NPY = os.path.join(DATA, 'npy')
RUNS = os.environ.get('U4K_RUNS', os.path.join(HERE, 'runs'))
S = 6
dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')


def load_rgb(p):
    return np.asarray(Image.open(p).convert('RGB'), dtype=np.uint8)


def psnr(a, b, peak=1.0):
    return 10 * math.log10(peak * peak / max(float(((a - b) ** 2).mean()), 1e-12))


# ---------------------------------------------------------------- data
def prep():
    os.makedirs(NPY, exist_ok=True)
    idx = json.load(open(os.path.join(DATA, 'index.json')))
    good = []
    for f in idx['frames']:
        k = f['k']
        paths = [os.path.join(DATA, d, f'{k}.png') for d in ('lr', 'lrprev', 'hr')]
        if f.get('bad') or not all(os.path.exists(p) for p in paths):
            continue
        lr, pv, hr = (load_rgb(p) for p in paths)
        if lr.shape != (360, 640, 3) or hr.shape != (2160, 3840, 3):
            continue
        d = hr.reshape(360, 6, 640, 6, 3).mean((1, 3)) / 255
        a, b = psnr(d, lr / 255), psnr(d, pv / 255)
        # HR must match its own LR frame at least as well as the previous one; detailed/motion frames legitimately
        # score only 22-26 dB against 360p (codec loss), so a high absolute bar would drop the most useful frames
        ok = a > 20 and a > b - 0.5
        print(f'k={k} val={f["val"]} psnr(down(HR),LR)={a:.2f} prev={b:.2f} {"ok" if ok else "DROP"}', flush=True)
        if not ok:
            continue
        np.save(os.path.join(NPY, f'lr_{k}.npy'), np.concatenate([lr, pv], 2))
        np.save(os.path.join(NPY, f'hr_{k}.npy'), hr)
        good.append({'k': k, 'val': f['val']})
    json.dump(good, open(os.path.join(NPY, 'good.json'), 'w'))
    print('good', len(good), 'val', sum(g['val'] for g in good))


class Frames:
    def __init__(self, val):
        g = json.load(open(os.path.join(NPY, 'good.json')))
        self.ks = [x['k'] for x in g if x['val'] == val]
        self.lr = {k: np.load(os.path.join(NPY, f'lr_{k}.npy')) for k in self.ks}
        self.hr = {k: np.load(os.path.join(NPY, f'hr_{k}.npy'), mmap_mode='r') for k in self.ks}

    def batch(self, n, p, rng):
        lrs, hrs = [], []
        for _ in range(n):
            k = self.ks[rng.integers(len(self.ks))]
            y, x = rng.integers(0, 360 - p), rng.integers(0, 640 - p)
            lr = self.lr[k][y:y + p, x:x + p].copy()
            hr = np.asarray(self.hr[k][y * S:(y + p) * S, x * S:(x + p) * S])
            if rng.random() < 0.15:
                lr[..., 3:] = lr[..., :3]  # paused / seek / scene-cut: previous frame == current
            if rng.random() < 0.5:
                lr, hr = lr[:, ::-1], hr[:, ::-1]
            lrs.append(lr); hrs.append(hr)
        lr = torch.from_numpy(np.ascontiguousarray(np.stack(lrs))).permute(0, 3, 1, 2).float().div(255)
        hr = torch.from_numpy(np.ascontiguousarray(np.stack(hrs))).permute(0, 3, 1, 2).float().div(255)
        return lr.to(dev), hr.to(dev)


class Crops:
    """bulk crops from extract.py (ffmpeg decode of the downloaded streams): lr [M,96,96,6], hr [M,576,576,3]"""

    def __init__(self):
        c = os.path.join(DATA, 'crops'); self.n = json.load(open(os.path.join(c, 'meta.json')))['count']
        self.lr = np.load(os.path.join(c, 'lr.npy'), mmap_mode='r'); self.hr = np.load(os.path.join(c, 'hr.npy'), mmap_mode='r')
        self.ks = range(self.n); self.P = self.lr.shape[1]

    def batch(self, n, p, rng):
        lrs, hrs = [], []
        for _ in range(n):
            i = int(rng.integers(self.n)); y, x = rng.integers(0, self.P - p + 1), rng.integers(0, self.P - p + 1)
            lr = np.array(self.lr[i, y:y + p, x:x + p]); hr = np.asarray(self.hr[i, y * S:(y + p) * S, x * S:(x + p) * S])
            if rng.random() < 0.15:
                lr[..., 3:] = lr[..., :3]
            if rng.random() < 0.5:
                lr, hr = lr[:, ::-1], hr[:, ::-1]
            lrs.append(lr); hrs.append(hr)
        lr = torch.from_numpy(np.ascontiguousarray(np.stack(lrs))).permute(0, 3, 1, 2).float().div(255)
        hr = torch.from_numpy(np.ascontiguousarray(np.stack(hrs))).permute(0, 3, 1, 2).float().div(255)
        return lr.to(dev), hr.to(dev)


def train_set():
    return Crops() if os.path.exists(os.path.join(DATA, 'crops', 'meta.json')) else Frames(False)


# ---------------------------------------------------------------- model
class Net(nn.Module):
    """6ch (frame, prev frame) -> head 3x3 -> L x (3x3 conv + ReLU) with global skip -> 1x1 to 108 -> pixel shuffle x6,
    added to bicubic(current frame). Every layer runs at 360p; only the 1x1 sub-pixel tail is evaluated per 4K pixel."""

    def __init__(self, C=32, L=4, F=0, R=8):
        super().__init__()
        self.C, self.L, self.F, self.R = C, L, F, R
        self.head = nn.Conv2d(6, C, 3, padding=1)
        self.body = nn.ModuleList([nn.Conv2d(C, C, 3, padding=1) for _ in range(L)])
        self.tail = nn.Conv2d(C, 3 * S * S, 1)
        nn.init.zeros_(self.tail.weight); nn.init.zeros_(self.tail.bias)
        if F:  # 4K stage: rank-R projection -> F sub-pixel features (ReLU) -> 3x3 F->F (ReLU) -> 3x3 F->3, all at 4K
            self.proj = nn.Conv2d(C, R, 1)
            self.tailF = nn.Conv2d(R, F * S * S, 1)
            self.c1 = nn.Conv2d(F, F, 3, padding=1)
            self.c2 = nn.Conv2d(F, 3, 3, padding=1)
            nn.init.zeros_(self.c2.weight); nn.init.zeros_(self.c2.bias)  # starts exactly at the 360p-only model

    def forward(self, x):
        cur = x[:, :3]
        h = F.relu(self.head(x - 0.5))
        f = h
        for c in self.body:
            f = F.relu(c(f))
        f = f + h
        r = F.pixel_shuffle(self.tail(f), S)
        if self.F:
            h0 = F.relu(F.pixel_shuffle(self.tailF(self.proj(f)), S))
            r = r + self.c2(F.relu(self.c1(h0)))
        base = F.interpolate(cur, scale_factor=S, mode='bicubic', align_corners=False)
        return base + r


class Disc(nn.Module):
    """Small patch critic on 4K crops: judges local texture realism."""

    def __init__(self, c=48):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.n = nn.Sequential(
            sn(nn.Conv2d(3, c, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(c, c * 2, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(c * 2, c * 4, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(c * 4, c * 4, 3, 1, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(c * 4, 1, 3, 1, 1)))

    def forward(self, x):
        return self.n(x * 2 - 1)


def charb(a, b):
    return torch.sqrt((a - b) ** 2 + 1e-6).mean()


def grad_loss(a, b):
    ga = (a[..., 1:, :] - a[..., :-1, :], a[..., :, 1:] - a[..., :, :-1])
    gb = (b[..., 1:, :] - b[..., :-1, :], b[..., :, 1:] - b[..., :, :-1])
    return sum((x - y).abs().mean() for x, y in zip(ga, gb))


def grid_loss(x, hr):
    """L1 of the sub-pixel-periodic high-pass pattern over each patch (what a pixel-shuffle checkerboard / dot grid is);
    real 4K content averages out to ~0 here, so match the HR profile rather than zero."""
    def prof(t):
        k = torch.ones(1, 1, S + 1, S + 1, device=t.device) / (S + 1) ** 2
        B, C, H, W = t.shape
        hp = t - F.conv2d(F.pad(t.reshape(B * C, 1, H, W), (S // 2,) * 4, mode='replicate'), k).reshape(B, C, H, W)
        return hp.reshape(B, C, H // S, S, W // S, S).mean((2, 4))
    return (prof(x) - prof(hr)).abs().mean()


def ckpt(name):
    return os.path.join(RUNS, name + '.pt')


def load_net(name):
    d = torch.load(ckpt(name), map_location='cpu')
    n = Net(d['C'], d['L'], d.get('F', 0), d.get('R', 8)); n.load_state_dict(d['sd']); return n.to(dev).eval()


@torch.no_grad()
def evaluate(net, val, rng_seed=0):
    """full held-out frames: PSNR and gradient-energy ratio vs real 2160p, against bicubic"""
    r = {'net': [], 'bic': [], 'net_sharp': [], 'bic_sharp': [], 'net_grid': [], 'hr_grid': []}
    for k in val.ks:
        lr = torch.from_numpy(val.lr[k]).permute(2, 0, 1)[None].float().div(255).to(dev)
        hr = torch.from_numpy(np.asarray(val.hr[k])).permute(2, 0, 1)[None].float().div(255).to(dev)
        out = net(lr).clamp(0, 1)
        bic = F.interpolate(lr[:, :3], scale_factor=S, mode='bicubic', align_corners=False).clamp(0, 1)
        ge = lambda t: (t[..., 1:, :] - t[..., :-1, :]).abs().mean() + (t[..., :, 1:] - t[..., :, :-1]).abs().mean()
        g = ge(hr)
        for nm, o in (('net', out), ('bic', bic)):
            r[nm].append(10 * torch.log10(1 / F.mse_loss(o, hr)).item())
            r[nm + '_sharp'].append((ge(o) / g).item())
        r['net_grid'].append(grid(out).item()); r['hr_grid'].append(grid(hr).item())
    return {k: round(float(np.mean(v)), 3) for k, v in r.items()}


def train(a):
    os.makedirs(RUNS, exist_ok=True)
    tr, va = train_set(), Frames(True)
    print('train', type(tr).__name__, len(tr.ks), 'val frames', len(va.ks), 'device', dev, flush=True)
    net = Net(a.C, a.L, a.F, a.R).to(dev)
    if a.init:  # continue from a trained (e.g. 360p-only) model; new 4K-stage layers keep their fresh init
        missing, unexpected = net.load_state_dict(torch.load(ckpt(a.init), map_location='cpu')['sd'], strict=False)
        print('init from', a.init, 'new:', missing, 'unexpected:', unexpected, flush=True)
    print('params', sum(p.numel() for p in net.parameters()), flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.iters, pct_start=0.05)
    rng = np.random.default_rng(1)
    t0 = time.time(); best = -1
    for it in range(1, a.iters + 1):
        lr, hr = tr.batch(a.batch, a.patch, rng)
        out = net(lr)
        loss = charb(out, hr) + 0.5 * grad_loss(out, hr)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if it % 500 == 0 or it == a.iters:
            net.eval(); ev = evaluate(net, va); net.train()
            print(f'it {it} loss {loss.item():.4f} {ev} {time.time() - t0:.0f}s', flush=True)
            if ev['net'] > best:
                best = ev['net']
                torch.save({'C': a.C, 'L': a.L, 'F': a.F, 'R': a.R, 'sd': net.state_dict(), 'eval': ev, 'it': it}, ckpt(a.name))


def gan(a):
    tr, va = train_set(), Frames(True)
    net = load_net(a.name).train()
    D = Disc().to(dev)
    og = torch.optim.Adam(net.parameters(), lr=a.glr, betas=(0.5, 0.99))
    od = torch.optim.Adam(D.parameters(), lr=a.glr * 2, betas=(0.5, 0.99))
    rng = np.random.default_rng(2); t0 = time.time()
    out_name = a.name + '_gan' + a.tag
    for it in range(1, a.iters + 1):
        lr, hr = tr.batch(a.batch, a.patch, rng)
        fake = net(lr)
        # critic (hinge)
        ld = F.relu(1 - D(hr)).mean() + F.relu(1 + D(fake.detach())).mean()
        od.zero_grad(set_to_none=True); ld.backward(); od.step()
        # generator: stay faithful at low frequencies, let the critic drive high-frequency texture
        lg = -D(fake).mean()
        low = charb(F.avg_pool2d(fake, S), F.avg_pool2d(hr, S))
        loss = a.wpix * charb(fake, hr) + low + a.wadv * lg + a.wgrad * grad_loss(fake, hr) + a.wgrid * grid_loss(fake, hr)
        og.zero_grad(set_to_none=True); loss.backward(); og.step()
        if it % 500 == 0 or it == a.iters:
            net.eval(); ev = evaluate(net, va); net.train()
            print(f'gan it {it} ld {ld.item():.3f} lg {lg.item():.3f} {ev} {time.time() - t0:.0f}s', flush=True)
            torch.save({'C': net.C, 'L': net.L, 'F': net.F, 'R': net.R, 'sd': net.state_dict(), 'eval': ev, 'it': it}, ckpt(f'{out_name}_{it}'))
    torch.save({'C': net.C, 'L': net.L, 'F': net.F, 'R': net.R, 'sd': net.state_dict(), 'eval': ev, 'it': a.iters}, ckpt(out_name))


def export(a):
    """write ../extension/sr-models.js: one u4k model (quality = with the 4K stage, fast = same weights without it)"""
    import base64
    d = torch.load(ckpt(a.name), map_location='cpu')
    assert d.get('F'), 'export needs a model with the 4K stage (F > 0); fast tier = the same model without it'
    sd = {k: v.float() for k, v in d['sd'].items()}
    names = ['head.weight', 'head.bias'] + [f'body.{i}.{t}' for i in range(d['L']) for t in ('weight', 'bias')] + \
            ['tail.weight', 'tail.bias', 'proj.weight', 'proj.bias', 'tailF.weight', 'tailF.bias', 'c1.weight', 'c1.bias', 'c2.weight', 'c2.bias']
    assert set(names) == set(sd), set(sd) ^ set(names)
    blob = np.concatenate([sd[n].numpy().reshape(-1) for n in names]).astype('<f2').tobytes()
    C, L, Fh, R = d['C'], d['L'], d['F'], d['R']
    trunk = 6 * 9 * C + L * 9 * C * C + 3 * S * S * C                     # MACs per source pixel
    stage = R * C + S * S * Fh * R + S * S * (9 * Fh * Fh + 9 * Fh * 3)
    model = {'arch': 'u4k', 'id': 'u4k', 'label': 'u4k-net x6', 'C': C, 'L': L, 'F': Fh, 'R': R, 'scale': S,
             'macsPerPixel': {'quality': trunk + stage, 'fast': trunk},
             # runs in real time only on ~360p-class sources (M1 Pro: 25 ms quality / 15 ms fast at 640x360)
             'maxSourcePixels': 270000,
             'license': 'MIT (custom-trained, TrueHDR)', 'eval': d.get('eval'),
             'tensors': [[n, list(sd[n].shape)] for n in names], 'blob': base64.b64encode(blob).decode()}
    p = os.path.join(HERE, '..', 'extension', 'sr-models.js')
    with open(p, 'w') as f:
        f.write('// TrueHDR super-resolution weights: u4k-net (docs/SR_SPEC.md). Generated by training/train.py export --name '
                f'{a.name}; do not edit.\n// blob = base64 little-endian float16, tensors concatenated in the listed order.\n'
                'globalThis.__TRUEHDR_SR_MODELS__ = (globalThis.__TRUEHDR_SR_MODELS__ || []);\n'
                f'globalThis.__TRUEHDR_SR_MODELS__.push({json.dumps(model, separators=(",", ":"))});\n')
    print('wrote', os.path.normpath(p), os.path.getsize(p), 'bytes; MAC/px quality', trunk + stage, 'fast', trunk)


@torch.no_grad()
def ref(a):
    net = load_net(a.name)
    if a.fast: net.F = 0  # the runtime's fast tier: same weights, 4K stage skipped
    for prm in net.parameters(): prm.data = prm.data.half().float()  # the shipped weights are float16
    lr = np.load(os.path.join(NPY, f'lr_{a.k}.npy'))
    out = net(torch.from_numpy(lr).permute(2, 0, 1)[None].float().div(255).to(dev)).clamp(0, 1)
    img = (out[0].permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
    p = os.path.join(RUNS, f'ref_{a.name}{"_fast" if a.fast else ""}_{a.k}.png'); Image.fromarray(img).save(p); print('wrote', p)


@torch.no_grad()
def cmp(a):
    """side-by-side 4K crops on held-out frames: bicubic | each --names model | real 2160p -> runs/cmp_<k>.png"""
    va = Frames(True); nets = [(n, load_net(n)) for n in a.names.split(',')]
    for k in ([a.k] if a.k else va.ks[::max(1, len(va.ks) // 4)][:4]):
        lr = torch.from_numpy(va.lr[k]).permute(2, 0, 1)[None].float().div(255).to(dev)
        hr = np.asarray(va.hr[k]); g = np.abs(np.diff(hr[::6, ::6].astype(np.int16), axis=1)).mean(2)
        # crop centred on the most detailed 480x480 region
        sc = torch.from_numpy(g.astype(np.float32))[None, None]; sc = F.avg_pool2d(sc, 80, 8)[0, 0]
        iy, ix = divmod(int(sc.argmax()), sc.shape[1]); y, x = iy * 8 * 6, ix * 8 * 6
        tiles = [F.interpolate(lr[:, :3], scale_factor=S, mode='bicubic', align_corners=False)] + [n(lr) for _, n in nets]
        tiles = [(t.clamp(0, 1)[0, :, y:y + 480, x:x + 480].permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8) for t in tiles]
        tiles.append(hr[y:y + 480, x:x + 480])
        p = os.path.join(RUNS, f'cmp_{k}.png'); Image.fromarray(np.concatenate(tiles, 1)).save(p)
        print('wrote', p, 'bicubic |', ' | '.join(n for n, _ in nets), '| real 2160p')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd'); ap.add_argument('--name', default='c32l4')
    ap.add_argument('--C', type=int, default=32); ap.add_argument('--L', type=int, default=4)
    ap.add_argument('--F', type=int, default=0); ap.add_argument('--R', type=int, default=8); ap.add_argument('--init', default=''); ap.add_argument('--tag', default=''); ap.add_argument('--fast', action='store_true')
    ap.add_argument('--iters', type=int, default=20000); ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--patch', type=int, default=48); ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--glr', type=float, default=1e-4)
    ap.add_argument('--wadv', type=float, default=0.01); ap.add_argument('--wpix', type=float, default=0.3); ap.add_argument('--wgrid', type=float, default=10.0); ap.add_argument('--wgrad', type=float, default=0.25)
    ap.add_argument('--k', type=int, default=0); ap.add_argument('--names', default='c32l6,c32l6_gan')
    a = ap.parse_args()
    {'prep': lambda: prep(), 'train': lambda: train(a), 'gan': lambda: gan(a), 'eval': lambda: print(evaluate(load_net(a.name), Frames(True))),
     'export': lambda: export(a), 'ref': lambda: ref(a), 'cmp': lambda: cmp(a)}[a.cmd]()
