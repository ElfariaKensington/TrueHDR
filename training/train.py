"""u4k-net multi-scale temporal video super-resolution trainer (360p -> 1440p => 4K).

Architecture (fused WebGPU compute pipeline, LeakyReLU(0.125), zero HR intermediate buffer round-trips):
  head 3x3 (6 -> C, LeakyReLU 0.125) -> L x (3x3 C -> C, LeakyReLU 0.125) + global skip -> 1x1 C -> 3*S^2 -> PixelShuffle(S) + bicubic(cur, S)

Resolution bands (matched by source pixel count w * h):
  s6  (<= 280k px, 360p,  6x): quality C=16 L=6 | fast C=12 L=4
  s4  (<= 520k px, 480p,  4x): quality C=16 L=5 | fast C=12 L=3
  s3  (<= 1.1M px, 720p,  3x): quality C=16 L=4 | fast C=12 L=3
  s2  (<= 2.8M px, 1080p, 2x): quality C=12 L=3 | fast C=8  L=2
  s2h (<= 5.2M px, 1440p, 2x): quality reuses s2_f (C=8 L=2) | fast C=8 L=1
"""
import argparse, base64, json, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from gridmetric import grid

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('U4K_DATA', os.path.join(HERE, 'data'))
RUNS = os.environ.get('U4K_RUNS', os.path.join(HERE, 'runs'))
dev = torch.device('mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu'))

SUITE = [
    # (name, band, tier, scale, C, L, patch, max_pixels, sup_iters, gan_iters)
    ('s6_q',  's6',  'quality', 6, 16, 6, 40,  280000, 1800, 350),
    ('s6_f',  's6',  'fast',    6, 12, 4, 40,  280000, 1400,   0),
    ('s4_q',  's4',  'quality', 4, 16, 5, 48,  520000, 1800, 350),
    ('s4_f',  's4',  'fast',    4, 12, 3, 48,  520000, 1400,   0),
    ('s3_q',  's3',  'quality', 3, 16, 4, 48, 1100000, 2000, 400),
    ('s3_f',  's3',  'fast',    3, 12, 3, 48, 1100000, 1400,   0),
    ('s2_q',  's2',  'quality', 2, 12, 3, 56, 2800000, 2200, 450),
    ('s2_f',  's2',  'fast',    2,  8, 2, 56, 2800000, 1800, 300),
    ('s2h_f', 's2h', 'fast',    2,  8, 1, 56, 5200000, 1500,   0),
]


class ScaleCrops:
    def __init__(self, S):
        self.S = S
        c = os.path.join(DATA, f'crops_s{S}')
        meta = json.load(open(os.path.join(c, 'meta.json')))
        self.n = meta['count']
        self.lr = np.load(os.path.join(c, 'lr.npy'), mmap_mode='r')
        self.hr = np.load(os.path.join(c, 'hr.npy'), mmap_mode='r')
        self.P = self.lr.shape[1]
        self.extra = None
        if S == 6 and os.path.exists(os.path.join(DATA, 'crops', 'meta.json')):
            m6 = json.load(open(os.path.join(DATA, 'crops', 'meta.json')))['count']
            lr6 = np.load(os.path.join(DATA, 'crops', 'lr.npy'), mmap_mode='r')
            hr6 = np.load(os.path.join(DATA, 'crops', 'hr.npy'), mmap_mode='r')
            self.extra = (m6, lr6, hr6, lr6.shape[1])

    def batch(self, n, p, rng):
        S = self.S
        p = min(p, self.P)
        lrs, hrs = [], []
        for _ in range(n):
            if self.extra is not None and rng.random() < 0.30:
                en, elr, ehr, ep = self.extra
                i = int(rng.integers(en))
                y = int(rng.integers(0, ep - p + 1))
                x = int(rng.integers(0, ep - p + 1))
                lr = np.array(elr[i, y:y + p, x:x + p], copy=True)
                hr = np.array(ehr[i, y * S:(y + p) * S, x * S:(x + p) * S], copy=True)
            else:
                i = int(rng.integers(self.n))
                y = int(rng.integers(0, self.P - p + 1))
                x = int(rng.integers(0, self.P - p + 1))
                lr = np.array(self.lr[i, y:y + p, x:x + p], copy=True)
                hr = np.array(self.hr[i, y * S:(y + p) * S, x * S:(x + p) * S], copy=True)
            if rng.random() < 0.15:
                lr[..., 3:] = lr[..., :3]
            if rng.random() < 0.5:
                lr, hr = lr[:, ::-1], hr[:, ::-1]
            if rng.random() < 0.5:
                lr, hr = lr[::-1, :], hr[::-1, :]
            lrs.append(lr)
            hrs.append(hr)
        lr_t = torch.from_numpy(np.ascontiguousarray(np.stack(lrs))).permute(0, 3, 1, 2).float().div(255)
        hr_t = torch.from_numpy(np.ascontiguousarray(np.stack(hrs))).permute(0, 3, 1, 2).float().div(255)
        return lr_t.to(dev), hr_t.to(dev)


class ScaleVal:
    def __init__(self, S):
        self.S = S
        c = os.path.join(DATA, f'crops_s{S}')
        vlr = np.load(os.path.join(c, 'val_lr.npy'))
        vhr = np.load(os.path.join(c, 'val_hr.npy'))
        self.ks = list(range(len(vlr)))
        self.lr = {k: vlr[k] for k in self.ks}
        self.hr = {k: vhr[k] for k in self.ks}


class Net(nn.Module):
    def __init__(self, C=16, L=4, S=3):
        super().__init__()
        assert C % 4 == 0 and L >= 1
        self.C, self.L, self.S = C, L, S
        self.head = nn.Conv2d(6, C, 3, padding=1)
        self.body = nn.ModuleList([nn.Conv2d(C, C, 3, padding=1) for _ in range(L)])
        self.tail = nn.Conv2d(C, 3 * S * S, 1)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, x):
        S = self.S
        cur = x[:, :3]
        h = F.leaky_relu(self.head(x - 0.5), 0.125)
        f = h
        for c in self.body:
            f = F.leaky_relu(c(f), 0.125)
        f = f + h
        r = F.pixel_shuffle(self.tail(f), S)
        base = F.interpolate(cur, scale_factor=S, mode='bicubic', align_corners=False)
        return base + r


class Disc(nn.Module):
    def __init__(self, c=36):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.n = nn.Sequential(
            sn(nn.Conv2d(3, c, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(c, c * 2, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(c * 2, c * 4, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(c * 4, c * 4, 3, 1, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(c * 4, 1, 3, 1, 1)),
        )

    def forward(self, x):
        return self.n(x * 2 - 1)


def detail_target(hr, amount=0.20):
    """Halo-clamped micro-contrast target: steepens 4K edges and fine texture while clamping strictly to local 5x5 extrema."""
    if amount <= 0:
        return hr
    b3 = F.avg_pool2d(F.pad(hr, (1, 1, 1, 1), mode='replicate'), 3, 1)
    b7 = F.avg_pool2d(F.pad(b3, (2, 2, 2, 2), mode='replicate'), 5, 1)
    fine = hr - b3
    mid = b3 - b7
    mag = fine.abs().amax(dim=1, keepdim=True)
    gate = ((mag - 0.006) / 0.020).clamp(0.0, 1.0)
    hi = F.max_pool2d(F.pad(hr, (2, 2, 2, 2), mode='replicate'), 5, 1)
    lo = -F.max_pool2d(F.pad(-hr, (2, 2, 2, 2), mode='replicate'), 5, 1)
    boosted = hr + amount * gate * (1.20 * fine + 0.40 * mid)
    return torch.min(torch.max(boosted, lo - 0.005), hi + 0.005).clamp(0.0, 1.0)


def charb(a, b):
    return torch.sqrt((a - b) ** 2 + 1e-6).mean()


def grad_loss(a, b):
    ga = (a[..., 1:, :] - a[..., :-1, :], a[..., :, 1:] - a[..., :, :-1],
          a[..., 1:, 1:] - a[..., :-1, :-1], a[..., 1:, :-1] - a[..., :-1, 1:])
    gb = (b[..., 1:, :] - b[..., :-1, :], b[..., :, 1:] - b[..., :, :-1],
          b[..., 1:, 1:] - b[..., :-1, :-1], b[..., 1:, :-1] - b[..., :-1, 1:])
    wts = (1.0, 1.0, 0.5, 0.5)
    return sum(w * (x - y).abs().mean() for w, x, y in zip(wts, ga, gb))


def multiscale_hp_loss(a, b):
    total = 0.0
    ca, cb = a, b
    for w in (0.55, 0.30, 0.15):
        if min(ca.shape[-2], ca.shape[-1]) < 8:
            break
        ba = F.avg_pool2d(F.pad(ca, (1, 1, 1, 1), mode='replicate'), 3, 1)
        bb = F.avg_pool2d(F.pad(cb, (1, 1, 1, 1), mode='replicate'), 3, 1)
        total = total + w * charb(ca - ba, cb - bb)
        ca, cb = F.avg_pool2d(ca, 2), F.avg_pool2d(cb, 2)
    return total


def grid_loss(x, hr, S):
    def prof(t):
        k = torch.ones(1, 1, S + 1, S + 1, device=t.device) / (S + 1) ** 2
        B, C, H, W = t.shape
        pl = S // 2
        pr = S - pl
        hp = t - F.conv2d(F.pad(t.reshape(B * C, 1, H, W), (pl, pr, pl, pr), mode='replicate'), k).reshape(B, C, H, W)
        return hp.reshape(B, C, H // S, S, W // S, S).mean((2, 4))
    return (prof(x) - prof(hr)).abs().mean()


def ckpt(name):
    return os.path.join(RUNS, name + '.pt')


def load_net(name):
    d = torch.load(ckpt(name), map_location='cpu')
    n = Net(d['C'], d['L'], d['S'])
    n.load_state_dict(d['sd'])
    return n.to(dev).eval()


@torch.no_grad()
def evaluate(net, val):
    S = net.S
    r = {'net': [], 'bic': [], 'net_sharp': [], 'bic_sharp': [], 'net_grid': [], 'hr_grid': []}
    for k in val.ks:
        lr = torch.from_numpy(np.array(val.lr[k], copy=True)).permute(2, 0, 1)[None].float().div(255).to(dev)
        hr = torch.from_numpy(np.array(val.hr[k], copy=True)).permute(2, 0, 1)[None].float().div(255).to(dev)
        out = net(lr).clamp(0, 1)
        bic = F.interpolate(lr[:, :3], scale_factor=S, mode='bicubic', align_corners=False).clamp(0, 1)
        ge = lambda t: (t[..., 1:, :] - t[..., :-1, :]).abs().mean() + (t[..., :, 1:] - t[..., :, :-1]).abs().mean()
        g = ge(hr)
        for nm, o in (('net', out), ('bic', bic)):
            r[nm].append(10 * torch.log10(1 / F.mse_loss(o, hr).clamp(min=1e-12)).item())
            r[nm + '_sharp'].append((ge(o) / g).item())
        c_win = max(2, min(20, out.shape[-1] // (S * 2)))
        r['net_grid'].append(grid(out, S=S, c=c_win).item())
        r['hr_grid'].append(grid(hr, S=S, c=c_win).item())
    return {k: round(float(np.mean(v)), 3) for k, v in r.items()}


def train_one(name, S, C, L, patch, iters, batch=16, lr_max=2.2e-3, usm=0.20):
    os.makedirs(RUNS, exist_ok=True)
    tr, va = ScaleCrops(S), ScaleVal(S)
    net = Net(C, L, S).to(dev)
    params = sum(p.numel() for p in net.parameters())
    print(f'=== TRAIN {name}: S={S} C={C} L={L} params={params} iters={iters} ===', flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=lr_max, betas=(0.9, 0.99), weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr_max, total_steps=iters, pct_start=0.06)
    rng = np.random.default_rng(100 + S * 10 + C + L)
    t0 = time.time()
    best_score = -1e9
    for it in range(1, iters + 1):
        lr_b, hr_b = tr.batch(batch, patch, rng)
        tgt = detail_target(hr_b, usm)
        out = net(lr_b)
        low = charb(F.avg_pool2d(out, S), F.avg_pool2d(hr_b, S))
        loss = (0.55 * charb(out, tgt) + 0.45 * low + 0.80 * grad_loss(out, tgt)
                + 0.60 * multiscale_hp_loss(out, tgt) + 4.0 * grid_loss(out, hr_b, S))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if it % 600 == 0 or it == iters:
            net.eval()
            ev = evaluate(net, va)
            net.train()
            score = ev['net'] + 2.0 * min(ev['net_sharp'], 1.06) - 2.0 * max(0.0, ev['net_grid'] - ev['hr_grid'] - 0.05)
            print(f'[{name}] it {it}/{iters} loss={loss.item():.4f} {ev} {time.time() - t0:.1f}s', flush=True)
            if score > best_score:
                best_score = score
                torch.save({'S': S, 'C': C, 'L': L, 'sd': net.state_dict(), 'eval': ev, 'it': it}, ckpt(name))


def gan_one(name, patch, iters, batch=16, glr=8e-5, usm=0.22, wadv=0.02):
    if iters <= 0:
        return name
    net = load_net(name).train()
    S = net.S
    tr, va = ScaleCrops(S), ScaleVal(S)
    D = Disc().to(dev)
    og = torch.optim.Adam(net.parameters(), lr=glr, betas=(0.5, 0.99))
    od = torch.optim.Adam(D.parameters(), lr=glr * 2, betas=(0.5, 0.99))
    rng = np.random.default_rng(500 + S)
    out_name = name + '_gan'
    t0 = time.time()
    best_sd = {k: v.cpu().clone() for k, v in net.state_dict().items()}
    best_ev = evaluate(net.eval(), va)
    net.train()
    best_score = best_ev['net'] + 2.5 * min(best_ev['net_sharp'], 1.10) - 4.0 * max(0.0, best_ev['net_grid'] - best_ev['hr_grid'] - 0.06)
    print(f'=== GAN {name} -> {out_name} (S={S}, iters={iters}) start={best_ev} ===', flush=True)
    for it in range(1, iters + 1):
        lr_b, hr_b = tr.batch(batch, patch, rng)
        tgt = detail_target(hr_b, usm)
        fake = net(lr_b)
        ld = F.relu(1.0 - D(tgt)).mean() + F.relu(1.0 + D(fake.detach())).mean()
        od.zero_grad(set_to_none=True)
        ld.backward()
        od.step()

        lg = -D(fake).mean()
        low = charb(F.avg_pool2d(fake, S), F.avg_pool2d(hr_b, S))
        s_a = torch.cat([lr_b[:4, :3], lr_b[:4, :3]], 1)
        s_b = torch.cat([lr_b[:4, :3], (lr_b[:4, :3] + torch.randn_like(lr_b[:4, :3]) * (1.0 / 255)).clamp(0, 1)], 1)
        t_lock = (net(s_a) - net(s_b)).abs().mean()

        loss = (0.45 * charb(fake, tgt) + 0.85 * low + wadv * lg + 0.70 * grad_loss(fake, tgt)
                + 0.50 * multiscale_hp_loss(fake, tgt) + 8.0 * grid_loss(fake, hr_b, S) + 0.60 * t_lock)
        og.zero_grad(set_to_none=True)
        loss.backward()
        og.step()
        if it % 175 == 0 or it == iters:
            net.eval()
            ev = evaluate(net, va)
            net.train()
            grid_excess = max(0.0, ev['net_grid'] - ev['hr_grid'] - 0.06)
            score = ev['net'] + 2.6 * min(ev['net_sharp'], 1.12) - 4.0 * grid_excess
            print(f'[{out_name}] it {it}/{iters} ld={ld.item():.3f} {ev} score={score:.3f} {time.time() - t0:.1f}s', flush=True)
            if score > best_score and ev['net'] >= ev['bic'] + 0.05:
                best_score = score
                best_ev = ev
                best_sd = {k: v.cpu().clone() for k, v in net.state_dict().items()}
    torch.save({'S': S, 'C': net.C, 'L': net.L, 'sd': best_sd, 'eval': best_ev, 'it': iters}, ckpt(out_name))
    return out_name


def pack_entry(ckpt_name, band, tier, max_pixels):
    d = torch.load(ckpt(ckpt_name), map_location='cpu')
    sd = {k: v.float() for k, v in d['sd'].items()}
    S, C, L = d['S'], d['C'], d['L']
    names = (['head.weight', 'head.bias']
             + [f'body.{i}.{t}' for i in range(L) for t in ('weight', 'bias')]
             + ['tail.weight', 'tail.bias'])
    assert set(names) == set(sd), set(sd) ^ set(names)
    blob = np.concatenate([sd[n].numpy().reshape(-1) for n in names]).astype('<f2').tobytes()
    macs = 6 * 9 * C + L * 9 * C * C + 3 * S * S * C
    return {
        'arch': 'u4k',
        'id': f'u4k-{band}-{tier}',
        'band': band,
        'tier': tier,
        'label': f'u4k {band} x{S}',
        'act': 'lrelu0125',
        'C': C, 'L': L, 'scale': S,
        'macsPerPixel': macs,
        'maxSourcePixels': max_pixels,
        'license': 'MIT (custom-trained, TrueHDR)',
        'eval': d.get('eval'),
        'tensors': [[n, list(sd[n].shape)] for n in names],
        'blob': base64.b64encode(blob).decode(),
    }


def export_suite():
    entries = []
    for name, band, tier, S, C, L, patch, max_px, _, gan_it in SUITE:
        final_ckpt = f'{name}_gan' if gan_it > 0 and os.path.exists(ckpt(f'{name}_gan')) else name
        entries.append(pack_entry(final_ckpt, band, tier, max_px))
    s2f_ckpt = 's2_f_gan' if os.path.exists(ckpt('s2_f_gan')) else 's2_f'
    entries.append(pack_entry(s2f_ckpt, 's2h', 'quality', 5200000))
    entries.sort(key=lambda m: (m['maxSourcePixels'], 0 if m['tier'] == 'quality' else 1))

    p = os.path.join(HERE, '..', 'extension', 'sr-models.js')
    with open(p, 'w') as f:
        f.write('// TrueHDR multi-scale temporal super-resolution weights (360p-1440p -> 4K, docs/SR_SPEC.md).\n'
                '// Generated by training/train.py suite; do not edit.\n'
                'globalThis.__TRUEHDR_SR_MODELS__ = [];\n')
        for m in entries:
            f.write(f'globalThis.__TRUEHDR_SR_MODELS__.push({json.dumps(m, separators=(",", ":"))});\n')
    print('wrote', os.path.normpath(p), os.path.getsize(p), 'bytes; models:', len(entries), flush=True)
    for m in entries:
        print(f"  {m['id']:18s} x{m['scale']} C={m['C']:2d} L={m['L']} maxPx={m['maxSourcePixels']:7d} eval={m['eval']}", flush=True)


@torch.no_grad()
def save_refs_and_cmps():
    os.makedirs(os.path.join(RUNS, 'par'), exist_ok=True)
    for name, band, tier, S, C, L, patch, max_px, _, gan_it in SUITE:
        final_ckpt = f'{name}_gan' if gan_it > 0 and os.path.exists(ckpt(f'{name}_gan')) else name
        net = load_net(final_ckpt)
        for prm in net.parameters():
            prm.data = prm.data.half().float()
        va = ScaleVal(S)
        lr = va.lr[0]
        hr = va.hr[0]
        Image.fromarray(lr[..., :3]).save(os.path.join(RUNS, 'par', f's{S}_cur.png'))
        Image.fromarray(lr[..., 3:]).save(os.path.join(RUNS, 'par', f's{S}_prev.png'))
        lr_t = torch.from_numpy(np.array(lr, copy=True)).permute(2, 0, 1)[None].float().div(255).to(dev)
        out = net(lr_t).clamp(0, 1)
        img = (out[0].permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
        Image.fromarray(img).save(os.path.join(RUNS, 'par', f'ref_{band}_{tier}.png'))
        if tier == 'quality':
            bic = F.interpolate(lr_t[:, :3], scale_factor=S, mode='bicubic', align_corners=False).clamp(0, 1)
            bic_img = (bic[0].permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
            Image.fromarray(np.concatenate([bic_img, img, hr], 1)).save(os.path.join(RUNS, f'cmp_{band}.png'))
    s2f_ckpt = 's2_f_gan' if os.path.exists(ckpt('s2_f_gan')) else 's2_f'
    net = load_net(s2f_ckpt)
    for prm in net.parameters():
        prm.data = prm.data.half().float()
    va = ScaleVal(2)
    lr_t = torch.from_numpy(np.array(va.lr[0], copy=True)).permute(2, 0, 1)[None].float().div(255).to(dev)
    img = (net(lr_t).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
    Image.fromarray(img).save(os.path.join(RUNS, 'par', 'ref_s2h_quality.png'))
    print('saved parity references and comparison strips in runs/par/ and runs/cmp_*.png', flush=True)


def run_suite():
    t0 = time.time()
    for name, band, tier, S, C, L, patch, max_px, sup_it, gan_it in SUITE:
        train_one(name, S, C, L, patch, sup_it)
        if gan_it > 0:
            gan_one(name, patch, gan_it)
    export_suite()
    save_refs_and_cmps()
    print(f'ALL DONE in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['suite', 'export', 'ref'])
    a = ap.parse_args()
    if a.cmd == 'suite':
        run_suite()
    elif a.cmd == 'export':
        export_suite()
    elif a.cmd == 'ref':
        save_refs_and_cmps()
