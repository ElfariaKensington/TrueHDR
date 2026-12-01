"""u4k-net v4: properly trained multi-band temporal SR (360p .. 1440p -> 4K).

Why v4: the v3 suite (build_all.py) trained each band for ~2k iterations on ~1-2k crops, so every band landed within
0.1-0.7 dB of plain bicubic and looked like bicubic. v4 trains on the large per-scale sets from extract.py
(data/crops_s{S}, ~12.8k crops each), runs 10x+ longer, and gives the x3 / x2 bands real capacity with a 2x2
pixel-unshuffle trunk (features at half source resolution: 4x the channels and 2x the receptive field per MAC).

  python3 train_v4.py all            # train every band (supervised + GAN), then export
  python3 train_v4.py band s2_q      # one config
  python3 train_v4.py export         # write extension/sr-models.js from the best checkpoints
  python3 train_v4.py ref            # PyTorch reference PNGs for dev/u4k/runtime-test.html
"""
import base64, json, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from train import charb, grad_loss, multiscale_hp_loss, grid_loss, detail_target, Disc
from gridmetric import grid

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('U4K_DATA', os.path.join(HERE, 'data'))
GAN_W = float(os.environ.get('U4K_GAN_W', '0.06'))
REAL_FRAC = float(os.environ.get('U4K_REAL_FRAC', '0.3'))  # share of real YouTube 360p pairs in s6 batches
PERC_W = float(os.environ.get('U4K_PERC_W', '0.0'))  # VGG16 relu1_2/2_2/3_3 L1 weight (v5 runs use 0.04)
GAN_PSNR_MARGIN = float(os.environ.get('U4K_GAN_MARGIN', '0.15'))  # shipped blend must beat bicubic PSNR by this
RUNS = os.environ.get('U4K_RUNS', os.path.join(HERE, 'runs', 'v4'))
OUT_JS = os.environ.get('U4K_OUT_JS', os.path.join(HERE, '..', 'extension', 'sr-models.js'))
dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

# name, band, tier, S (output scale), U (unshuffle), C, L, patch (LR px), maxSourcePixels, sup_iters, gan_iters, usm
# Sized from browser (Dawn/Metal, M1 Pro) timings: quality <= ~20 ms, fast <= ~12 ms per frame. C > 24 falls off a
# shader-throughput cliff (C=32 L=6 ran 96 ms at 360p vs 19 ms for C=24 L=6 at 480p), so C is capped at 24.
SUITE = [
    ('s2_q',  's2',  'quality', 2, 2, 16, 5, 56, 2800000, 14000, 1500, 0.45),
    ('s2_f',  's2',  'fast',    2, 2, 12, 3, 56, 2800000, 10000, 2500, 0.40),
    ('s2h_f', 's2h', 'fast',    2, 2,  8, 2, 56, 5200000,  8000, 2000, 0.30),
    ('s3_q',  's3',  'quality', 3, 2, 24, 5, 48, 1100000, 14000, 1500, 0.40),
    ('s3_f',  's3',  'fast',    3, 2, 20, 4, 48, 1100000, 10000, 2500, 0.34),
    ('s4_q',  's4',  'quality', 4, 1, 24, 6, 40,  520000, 14000, 1500, 0.26),
    ('s4_f',  's4',  'fast',    4, 1, 16, 4, 40,  520000, 10000, 2500, 0.22),
    ('s6_q',  's6',  'quality', 6, 1, 24, 8, 32,  280000, 14000, 1500, 0.26),
    ('s6_f',  's6',  'fast',    6, 1, 20, 4, 32,  280000, 10000, 2500, 0.22),
]
# v5 (U4K_SUITE=v5): pristine Netflix + YouTube-calibrated AV1/VP9/x264 data, perceptual loss, kernel without the C32
# cliff (per-tap unroll <= 18). Sizes from Safarium per-pass timestamps (quality <= ~20 ms, fast <= ~10 ms SR).
SUITE_V5 = [
    ('s2_q',   's2',  'quality', 2, 2, 16, 8, 56, 2800000, 16000, 1500, 0.45),
    ('s2_f',   's2',  'fast',    2, 2, 12, 3, 56, 2800000, 10000, 1500, 0.40),
    ('s2h_q',  's2h', 'quality', 2, 2, 16, 4, 56, 5200000, 12000, 1500, 0.40),
    ('s2h_f',  's2h', 'fast',    2, 2,  8, 2, 56, 5200000,  8000, 1500, 0.30),
    ('s3_q',   's3',  'quality', 3, 2, 32, 5, 48, 1100000, 16000, 1500, 0.40),
    ('s3_f',   's3',  'fast',    3, 2, 24, 3, 48, 1100000, 10000, 1500, 0.34),
    ('s4_q',   's4',  'quality', 4, 1, 24, 6, 40,  520000, 12000, 1500, 0.26),
    ('s4u_q',  's4',  'quality', 4, 2, 32, 8, 40,  520000, 16000, 1500, 0.26),
    ('s4_f',   's4',  'fast',    4, 1, 16, 4, 40,  520000, 10000, 1500, 0.22),
    ('s6_q',   's6',  'quality', 6, 1, 32, 6, 32,  280000, 16000, 1500, 0.26),
    ('s6_f',   's6',  'fast',    6, 1, 24, 4, 32,  280000, 10000, 1500, 0.22),
]
if os.environ.get('U4K_SUITE') == 'v5':
    SUITE = SUITE_V5
# Which checkpoint ships for each (band, tier). s2h quality reuses the s2 fast net (1440p has 1.8x the pixels of 1080p).
SHIP = [('s6', 'quality', 's6_q'), ('s6', 'fast', 's6_f'), ('s4', 'quality', 's4_q'), ('s4', 'fast', 's4_f'),
        ('s3', 'quality', 's3_q'), ('s3', 'fast', 's3_f'), ('s2', 'quality', 's2_q'), ('s2', 'fast', 's2_f'),
        ('s2h', 'quality', 's2_f'), ('s2h', 'fast', 's2h_f')]
if os.environ.get('U4K_SUITE') == 'v5':
    SHIP = [('s6', 'quality', 's6_q'), ('s6', 'fast', 's6_f'), ('s4', 'quality', os.environ.get('U4K_S4Q', 's4_q')),
            ('s4', 'fast', 's4_f'), ('s3', 'quality', 's3_q'), ('s3', 'fast', 's3_f'), ('s2', 'quality', 's2_q'),
            ('s2', 'fast', 's2_f'), ('s2h', 'quality', 's2h_q'), ('s2h', 'fast', 's2h_f')]
MAXPX = {'s6': 280000, 's4': 520000, 's3': 1100000, 's2': 2800000, 's2h': 5200000}


class Net(nn.Module):
    # R (recurrent, RRN-style): the head also sees the previous frame's trunk features (hidden state, C channels on
    # the feature grid). No motion alignment: the net learns where the carried detail is still valid.
    def __init__(self, C, L, S, U=1, R=False):
        super().__init__()
        assert C % 4 == 0 and L >= 1 and U in (1, 2)
        self.C, self.L, self.S, self.U, self.R = C, L, S, U, bool(R)
        self.head = nn.Conv2d(6 * U * U + (C if R else 0), C, 3, padding=1)
        self.body = nn.ModuleList([nn.Conv2d(C, C, 3, padding=1) for _ in range(L)])
        self.tail = nn.Conv2d(C, 3 * (U * S) ** 2, 1)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, x, hid=None, return_hidden=False):
        cur = x[:, :3]
        xi = x - 0.5
        if self.U > 1:
            xi = F.pixel_unshuffle(xi, self.U)
        if self.R:
            if hid is None:
                hid = torch.zeros(xi.shape[0], self.C, xi.shape[2], xi.shape[3], device=xi.device, dtype=xi.dtype)
            xi = torch.cat([xi, hid], 1)
        h = F.leaky_relu(self.head(xi), 0.125)
        f = h
        for c in self.body:
            f = F.leaky_relu(c(f), 0.125)
        f = f + h
        r = F.pixel_shuffle(self.tail(f), self.U * self.S)
        out = F.interpolate(cur, scale_factor=self.S, mode='bicubic', align_corners=False) + r
        return (out, f) if return_hidden else out


def macs_per_px(C, L, S, U):
    return (6 * U * U * C * 9 + L * C * C * 9 + C * 3 * (U * S) ** 2) // (U * U)


def ckpt(name):
    return os.path.join(RUNS, name + '.pt')


def load_net(name):
    d = torch.load(name if name.endswith('.pt') else ckpt(name), map_location='cpu')
    n = Net(d['C'], d['L'], d['S'], d.get('U', 1), d.get('R', False))
    n.load_state_dict(d['sd'])
    return n.to(dev).eval(), d


class Bank:
    """Training crops resident on the GPU as uint8; random sub-crops + flips per batch."""

    def __init__(self, S):
        self.S = S
        c = os.path.join(DATA, f'crops_s{S}')
        meta = json.load(open(os.path.join(c, 'meta.json')))
        n = min(meta['count'], np.load(os.path.join(c, 'lr.npy'), mmap_mode='r').shape[0])
        lr = np.load(os.path.join(c, 'lr.npy'), mmap_mode='r')[:n]
        hr = np.load(os.path.join(c, 'hr.npy'), mmap_mode='r')[:n]
        keep = np.array([lr[i].max() > 0 for i in range(n)])
        self.lr = torch.from_numpy(np.ascontiguousarray(lr[keep])).permute(0, 3, 1, 2).contiguous().to(dev)
        self.hr = torch.from_numpy(np.ascontiguousarray(hr[keep])).permute(0, 3, 1, 2).contiguous().to(dev)
        self.P = self.lr.shape[-1]
        self.real = None
        rc = os.path.join(DATA, 'crops', 'meta.json')
        if S == 6 and os.path.exists(rc) and REAL_FRAC > 0:
            # Real YouTube 360p (AV1) frames aligned to the 4K stream: one fixed P x P sub-crop per sample.
            m = json.load(open(rc))['count']
            rlr = np.load(os.path.join(DATA, 'crops', 'lr.npy'), mmap_mode='r')
            rhr = np.load(os.path.join(DATA, 'crops', 'hr.npy'), mmap_mode='r')
            rp = rlr.shape[1]
            g = np.random.default_rng(6)
            P = self.P
            L_, H_ = [], []
            for i in range(m):
                y, x = int(g.integers(0, rp - P + 1)), int(g.integers(0, rp - P + 1))
                L_.append(np.array(rlr[i, y:y + P, x:x + P]))
                H_.append(np.array(rhr[i, y * 6:(y + P) * 6, x * 6:(x + P) * 6]))
            self.real = (torch.from_numpy(np.stack(L_)).permute(0, 3, 1, 2).contiguous().to(dev),
                         torch.from_numpy(np.stack(H_)).permute(0, 3, 1, 2).contiguous().to(dev))
        print(f'[bank s{S}] synthetic={self.lr.shape[0]} real={0 if self.real is None else self.real[0].shape[0]} P={self.P}', flush=True)

    def batch(self, n, p, g):
        S = self.S
        n_real = int(round(n * REAL_FRAC)) if self.real is not None else 0
        out_l, out_h = [], []
        for src, k in ((self.real, n_real), ((self.lr, self.hr), n - n_real)):
            if k <= 0:
                continue
            L_, H_ = src
            idx = torch.from_numpy(g.integers(0, L_.shape[0], k)).to(dev)
            y = int(g.integers(0, self.P - p + 1))
            x = int(g.integers(0, self.P - p + 1))
            out_l.append(L_[idx, :, y:y + p, x:x + p])
            out_h.append(H_[idx, :, y * S:(y + p) * S, x * S:(x + p) * S])
        lr = torch.cat(out_l).float().div_(255)
        hr = torch.cat(out_h).float().div_(255)
        if g.random() < 0.5:
            lr, hr = lr.flip(-1), hr.flip(-1)
        if g.random() < 0.5:
            lr, hr = lr.flip(-2), hr.flip(-2)
        if g.random() < 0.5:
            lr, hr = lr.transpose(-1, -2), hr.transpose(-1, -2)
        st = torch.from_numpy(g.random(lr.shape[0]) < 0.12).to(dev)  # static frames: prev == cur
        lr = torch.where(st[:, None, None, None], torch.cat([lr[:, :3], lr[:, :3]], 1), lr)
        return lr.contiguous(), hr.contiguous()


class Val:
    def __init__(self, S):
        c = os.path.join(DATA, f'crops_s{S}')
        self.lr = torch.from_numpy(np.load(os.path.join(c, 'val_lr.npy'))).permute(0, 3, 1, 2).float().div(255)
        self.hr = torch.from_numpy(np.load(os.path.join(c, 'val_hr.npy'))).permute(0, 3, 1, 2).float().div(255)
        # Drop flat samples (black frames / fades): their edge energy is ~0, which makes the sharpness ratio inf/NaN.
        g = (self.hr[..., 1:, :] - self.hr[..., :-1, :]).abs().mean((1, 2, 3)) + (self.hr[..., :, 1:] - self.hr[..., :, :-1]).abs().mean((1, 2, 3))
        keep = g > 0.01
        self.lr, self.hr = self.lr[keep], self.hr[keep]


@torch.no_grad()
def evaluate(net, va):
    S = net.S
    r = {'net': [], 'bic': [], 'net_sharp': [], 'bic_sharp': [], 'net_grid': [], 'hr_grid': []}
    ge = lambda t: (t[..., 1:, :] - t[..., :-1, :]).abs().mean() + (t[..., :, 1:] - t[..., :, :-1]).abs().mean()
    for k in range(va.lr.shape[0]):
        lr = va.lr[k:k + 1].to(dev)
        hr = va.hr[k:k + 1].to(dev)
        out = net(lr).clamp(0, 1)
        bic = F.interpolate(lr[:, :3], scale_factor=S, mode='bicubic', align_corners=False).clamp(0, 1)
        g = ge(hr)
        for nm, o in (('net', out), ('bic', bic)):
            r[nm].append(10 * torch.log10(1 / F.mse_loss(o, hr).clamp(min=1e-12)).item())
            r[nm + '_sharp'].append((ge(o) / g).item())
        cw = max(2, min(20, out.shape[-1] // (S * 2)))
        r['net_grid'].append(grid(out, S=S, c=cw).item())
        r['hr_grid'].append(grid(hr, S=S, c=cw).item())
    return {k: round(float(np.mean(v)), 3) for k, v in r.items()}


def score_of(ev, sharp_cap=1.05, w_sharp=2.5):
    return ev['net'] + w_sharp * min(ev['net_sharp'], sharp_cap) - 4.0 * max(0.0, ev['net_grid'] - ev['hr_grid'] - 0.05)


class VGGFeat(nn.Module):
    """VGG16 conv1_1 .. relu3_3 (official torchvision weights, data/vgg/vgg16_relu3_3.pth), frozen."""
    CFG = [(0, 3, 64), (2, 64, 64), 'P', (5, 64, 128), (7, 128, 128), 'P', (10, 128, 256), (12, 256, 256), (14, 256, 256)]

    def __init__(self):
        super().__init__()
        sd = torch.load(os.path.join(DATA, 'vgg', 'vgg16_relu3_3.pth'), map_location='cpu')
        self.convs = nn.ModuleList()
        for c in self.CFG:
            if c == 'P':
                continue
            i, ci, co = c
            conv = nn.Conv2d(ci, co, 3, padding=1)
            conv.weight.data.copy_(sd[f'features.{i}.weight']); conv.bias.data.copy_(sd[f'features.{i}.bias'])
            self.convs.append(conv)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        for q in self.parameters():
            q.requires_grad_(False)

    def forward(self, x):
        x = (x - self.mean) / self.std
        feats, k = [], 0
        for c in self.CFG:
            if c == 'P':
                x = F.max_pool2d(x, 2)
                continue
            x = F.relu(self.convs[k](x)); k += 1
            if c[0] in (2, 7, 14):
                feats.append(x)
        return feats


_VGG = None
_PSTEP = 0


def perceptual(out, tgt):
    global _VGG
    if _VGG is None:
        _VGG = VGGFeat().to(dev).eval()
    n = max(1, out.shape[0] // 2)  # half the batch: VGG at HR patch size is the expensive part
    fa, fb = _VGG(out[:n]), _VGG(tgt[:n])
    return sum((x - y).abs().mean() for x, y in zip(fa, fb)) / len(fa)


def sup_loss(out, hr, tgt, S):
    low = charb(F.avg_pool2d(out, S), F.avg_pool2d(hr, S))
    loss = (0.6 * charb(out, tgt) + 0.4 * low + 0.8 * grad_loss(out, tgt)
            + 0.6 * multiscale_hp_loss(out, tgt) + 4.0 * grid_loss(out, hr, S))
    global _PSTEP
    _PSTEP += 1
    if PERC_W > 0 and (_PSTEP & 1):  # every other step: VGG at HR patch size dominates the step time
        loss = loss + 2 * PERC_W * perceptual(out, tgt)
    return loss


def train_band(cfg, bank, va):
    name, band, tier, S, U, C, L, patch, maxpx, sup_it, gan_it, usm = cfg
    os.makedirs(RUNS, exist_ok=True)
    net = Net(C, L, S, U).to(dev)
    print(f'=== {name}: S={S} U={U} C={C} L={L} params={sum(p.numel() for p in net.parameters())} '
          f'macs/px={macs_per_px(C, L, S, U)} sup={sup_it} gan={gan_it} ===', flush=True)
    g = np.random.default_rng(1000 + S * 37 + C + L)
    batch = 32
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, betas=(0.9, 0.99), weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=sup_it, pct_start=0.04, final_div_factor=200)
    best, t0 = -1e9, time.time()
    ev_every = max(500, sup_it // 24)
    for it in range(1, sup_it + 1):
        lr_b, hr_b = bank.batch(batch, patch, g)
        out = net(lr_b)
        loss = sup_loss(out, hr_b, detail_target(hr_b, usm), S)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        opt.step()
        sched.step()
        if it % ev_every == 0 or it == sup_it:
            net.eval(); ev = evaluate(net, va); net.train()
            sc = score_of(ev)
            print(f'[{name}] it {it}/{sup_it} loss={loss.item():.4f} {ev} d={ev["net"] - ev["bic"]:+.2f}dB score={sc:.3f} {time.time() - t0:.0f}s', flush=True)
            if sc > best and it >= sup_it // 3:
                best = sc
                torch.save({'S': S, 'U': U, 'C': C, 'L': L, 'sd': net.state_dict(), 'eval': ev, 'it': it}, ckpt(name))
    if gan_it > 0:
        gan_phase(cfg, bank, va, g)


def gan_phase(cfg, bank, va, g=None):
    name, band, tier, S, U, C, L, patch, maxpx, sup_it, gan_it, usm = cfg
    g = g or np.random.default_rng(7000 + S * 37 + C + L)
    batch = 32
    # Adversarial fine-tune: texture/edge detail beyond what L1 can produce, guarded by PSNR, grid and temporal locks.
    net, d = load_net(name)
    net.train()
    D = Disc().to(dev)
    og = torch.optim.Adam(net.parameters(), lr=6e-5, betas=(0.5, 0.99))
    od = torch.optim.Adam(D.parameters(), lr=1.2e-4, betas=(0.5, 0.99))
    net.eval(); best_ev = evaluate(net, va); net.train()
    gscore = lambda ev: score_of(ev, 1.0, 6.0)  # perceived 4K = edge energy close to the crisp target
    best = gscore(best_ev)
    print(f'=== GAN {name}: start {best_ev} gscore={best:.3f} ===', flush=True)
    best_sd = None
    # Network interpolation (ESRGAN): blends of the supervised and current GAN weights give a smooth
    # fidelity <-> detail trade-off; pure GAN overshoots (sharpness past the target, PSNR below bicubic).
    sup_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
    probe = Net(C, L, S, U).to(dev).eval()
    best_alpha = None
    t0 = time.time()
    for it in range(1, gan_it + 1):
        lr_b, hr_b = bank.batch(batch // 2, patch, g)
        tgt = detail_target(hr_b, usm)
        fake = net(lr_b)
        ld = F.relu(1.0 - D(tgt)).mean() + F.relu(1.0 + D(fake.detach())).mean()
        od.zero_grad(set_to_none=True); ld.backward(); od.step()
        cur = lr_b[:4, :3]
        noisy = (cur + torch.randn_like(cur) / 255).clamp(0, 1)
        t_lock = (net(torch.cat([cur, cur], 1)) - net(torch.cat([noisy, noisy], 1))).abs().mean()
        loss = sup_loss(fake, hr_b, tgt, S) + GAN_W * (-D(fake).mean()) + 0.6 * t_lock
        og.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        og.step()
        if it % 250 == 0 or it == gan_it:
            cur_sd = net.state_dict()
            for alpha in (0.25, 0.5, 0.75, 1.0):
                blend = {k: sup_sd[k] * (1 - alpha) + cur_sd[k].detach() * alpha for k in sup_sd}
                probe.load_state_dict(blend)
                ev = evaluate(probe, va)
                sc = gscore(ev)
                ok = ev['net'] >= ev['bic'] + GAN_PSNR_MARGIN and ev['net_grid'] <= ev['hr_grid'] + 0.05
                print(f'[{name}_gan] it {it}/{gan_it} a={alpha} {ev} d={ev["net"] - ev["bic"]:+.2f}dB score={sc:.3f} ok={ok} {time.time() - t0:.0f}s', flush=True)
                if ok and sc > best:
                    best, best_ev, best_alpha = sc, ev, (it, alpha)
                    best_sd = {k: v.detach().cpu().clone() for k, v in blend.items()}
    if best_sd is not None:
        torch.save({'S': S, 'U': U, 'C': C, 'L': L, 'sd': best_sd, 'eval': best_ev, 'it': gan_it, 'gan': True}, ckpt(name))
        print(f'[{name}] shipped GAN weights (it, alpha)={best_alpha} {best_ev}', flush=True)
    else:
        print(f'[{name}] GAN never beat the supervised net; keeping supervised weights', flush=True)


def run(names):
    by_s = {}
    for cfg in SUITE:
        if cfg[0] in names:
            by_s.setdefault(cfg[3], []).append(cfg)
    for S, cfgs in by_s.items():
        bank, va = Bank(S), Val(S)
        for cfg in cfgs:
            train_band(cfg, bank, va)
        del bank
        if dev.type == 'mps':
            torch.mps.empty_cache()


class SeqBank:
    """T-frame sequence crops (extract_seq.py) resident on the GPU as uint8."""

    def __init__(self, S):
        c = os.path.join(DATA, f'seq_s{S}')
        meta = json.load(open(os.path.join(c, 'meta.json')))
        n = meta['count']
        self.S, self.T, self.P = S, meta['T'], meta['P']
        self.lr = torch.from_numpy(np.ascontiguousarray(np.load(os.path.join(c, 'lr.npy'), mmap_mode='r')[:n])).to(dev)
        self.hr = torch.from_numpy(np.ascontiguousarray(np.load(os.path.join(c, 'hr.npy'), mmap_mode='r')[:n])).to(dev)
        vl = torch.from_numpy(np.load(os.path.join(c, 'val_lr.npy'))).permute(0, 1, 4, 2, 3).float().div(255)
        vh = torch.from_numpy(np.load(os.path.join(c, 'val_hr.npy'))).permute(0, 1, 4, 2, 3).float().div(255)
        g = (vh[..., 1:, :] - vh[..., :-1, :]).abs().mean((1, 2, 3, 4))
        self.vl, self.vh = vl[g > 0.01], vh[g > 0.01]
        print(f'[seqbank s{S}] train={n} T={self.T} P={self.P} val={self.vl.shape[0]}', flush=True)

    def batch(self, n, p, g):
        S = self.S
        idx = torch.from_numpy(g.integers(0, self.lr.shape[0], n)).to(dev)
        y, x = int(g.integers(0, self.P - p + 1)), int(g.integers(0, self.P - p + 1))
        lr = self.lr[idx, :, y:y + p, x:x + p].permute(0, 1, 4, 2, 3).float().div_(255)
        hr = self.hr[idx, :, y * S:(y + p) * S, x * S:(x + p) * S].permute(0, 1, 4, 2, 3).float().div_(255)
        if g.random() < 0.5:
            lr, hr = lr.flip(-1), hr.flip(-1)
        if g.random() < 0.5:
            lr, hr = lr.flip(-2), hr.flip(-2)
        if g.random() < 0.5:
            lr, hr = lr.transpose(-1, -2), hr.transpose(-1, -2)
        return lr.contiguous(), hr.contiguous()


def run_seq(net, lr, keep_from=0):
    """lr [B, T, 3, h, w] -> outputs for frames >= keep_from (prev frame = frame t-1; hidden carried if net.R)."""
    hid, outs = None, []
    for t in range(lr.shape[1]):
        x = torch.cat([lr[:, t], lr[:, max(t - 1, 0)]], 1)
        if net.R:
            o, hid = net(x, hid, return_hidden=True)
        else:
            o = net(x)
        if t >= keep_from:
            outs.append(o)
    return outs


@torch.no_grad()
def evaluate_seq(net, sb):
    """Mean over val sequences of frames 2..T-1 (after the hidden state has warmed up)."""
    S = net.S
    r = {'net': [], 'bic': [], 'net_sharp': [], 'bic_sharp': [], 'net_grid': [], 'hr_grid': []}
    ge = lambda t: (t[..., 1:, :] - t[..., :-1, :]).abs().mean() + (t[..., :, 1:] - t[..., :, :-1]).abs().mean()
    for k in range(sb.vl.shape[0]):
        lr = sb.vl[k:k + 1].to(dev)
        outs = run_seq(net, lr, keep_from=2)
        for j, o in enumerate(outs):
            t = j + 2
            hr = sb.vh[k:k + 1, t].to(dev)
            o = o.clamp(0, 1)
            bic = F.interpolate(lr[:, t], scale_factor=S, mode='bicubic', align_corners=False).clamp(0, 1)
            g = ge(hr)
            for nm, im in (('net', o), ('bic', bic)):
                r[nm].append(10 * torch.log10(1 / F.mse_loss(im, hr).clamp(min=1e-12)).item())
                r[nm + '_sharp'].append((ge(im) / g).item())
            cw = max(2, min(20, o.shape[-1] // (S * 2)))
            r['net_grid'].append(grid(o, S=S, c=cw).item())
            r['hr_grid'].append(grid(hr, S=S, c=cw).item())
    return {k: round(float(np.mean(v)), 3) for k, v in r.items()}


def train_rec(cfg, iters=4000, lr_max=5e-4, batch=12):
    """Fine-tune checkpoint `name` (non-recurrent) into `name_r` (recurrent). Hidden-input weights start at zero, so the
    recurrent net starts exactly equal to the base net; unrolled over the T-frame sequences."""
    name, band, tier, S, U, C, L, patch, maxpx, sup_it, gan_it, usm = cfg
    sb = SeqBank(S)
    base, d = load_net(name)
    net = Net(C, L, S, U, R=True).to(dev)
    sd = {k: v.clone() for k, v in base.state_dict().items()}
    hw = torch.zeros(C, 6 * U * U + C, 3, 3, device=dev)
    hw[:, :6 * U * U] = sd['head.weight']
    sd['head.weight'] = hw
    net.load_state_dict(sd)
    ev0 = evaluate_seq(base, sb)
    print(f'=== REC {name}: base on sequences {ev0} ===', flush=True)
    best, best_ev, best_sd = score_of(ev0, 1.0, 6.0), ev0, None
    opt = torch.optim.Adam(net.parameters(), lr=lr_max, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=lr_max * 0.02)
    g = np.random.default_rng(31000 + S * 37 + C + L)
    p = min(patch, sb.P - (sb.P % 2))
    t0 = time.time()
    net.train()
    for it in range(1, iters + 1):
        lr_b, hr_b = sb.batch(batch, p, g)
        outs = run_seq(net, lr_b)
        loss = sum(sup_loss(o, hr_b[:, t], detail_target(hr_b[:, t], usm), S) for t, o in enumerate(outs)) / len(outs)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        opt.step(); sched.step()
        if it % 500 == 0 or it == iters:
            net.eval(); ev = evaluate_seq(net, sb); net.train()
            sc = score_of(ev, 1.0, 6.0)
            ok = ev['net'] >= ev['bic'] + 0.05 and ev['net_grid'] <= ev['hr_grid'] + 0.05
            print(f'[{name}_r] it {it}/{iters} loss={loss.item():.4f} {ev} d={ev["net"] - ev["bic"]:+.2f}dB '
                  f'vs base {ev["net"] - ev0["net"]:+.2f}dB score={sc:.3f} ok={ok} {time.time() - t0:.0f}s', flush=True)
            if ok and sc > best:
                best, best_ev = sc, ev
                best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    if best_sd is None:
        print(f'[{name}_r] recurrence never beat the base net on sequences; not saved', flush=True)
        return
    torch.save({'S': S, 'U': U, 'C': C, 'L': L, 'R': True, 'sd': best_sd, 'eval': best_ev, 'base_eval_seq': ev0}, ckpt(name + '_r'))
    print(f'[{name}_r] saved {best_ev} (base {ev0})', flush=True)


def pack_entry(ck, band, tier):
    d = torch.load(ck if ck.endswith('.pt') else ckpt(ck), map_location='cpu')
    sd = {k: v.float() for k, v in d['sd'].items()}
    S, U, C, L, R = d['S'], d.get('U', 1), d['C'], d['L'], bool(d.get('R', False))
    names = ['head.weight', 'head.bias'] + [f'body.{i}.{t}' for i in range(L) for t in ('weight', 'bias')] + ['tail.weight', 'tail.bias']
    assert set(names) == set(sd), set(sd) ^ set(names)
    blob = np.concatenate([sd[n].numpy().reshape(-1) for n in names]).astype('<f2').tobytes()
    return {
        'arch': 'u4k', 'id': f'u4k-{band}-{tier}', 'band': band, 'tier': tier, 'label': f'u4k {band} x{S}',
        'act': 'lrelu0125', 'C': C, 'L': L, 'scale': S, 'U': U, 'R': R, 'ckpt': os.path.basename(ck),
        'macsPerPixel': macs_per_px(C, L, S, U) + (9 * C * C // (U * U) if R else 0), 'maxSourcePixels': MAXPX[band],
        'license': 'MIT (custom-trained, TrueHDR)', 'eval': d.get('eval'),
        'tensors': [[n, list(sd[n].shape)] for n in names], 'blob': base64.b64encode(blob).decode(),
    }


def export():
    lines = ['// TrueHDR multi-band temporal super-resolution weights (360p-1440p -> 4K, docs/SR_SPEC.md).',
             '// Generated by training/train_v4.py export; do not edit.',
             'globalThis.__TRUEHDR_SR_MODELS__ = [];']
    for band, tier, ck in SHIP:
        e = pack_entry(ck, band, tier)
        print(f'{e["id"]}: {ck} C={e["C"]} L={e["L"]} U={e["U"]} macs/px={e["macsPerPixel"]} eval={e["eval"]}')
        lines.append('globalThis.__TRUEHDR_SR_MODELS__.push(' + json.dumps(e, separators=(',', ':')) + ');')
    open(OUT_JS, 'w').write('\n'.join(lines) + '\n')
    print(f'wrote {OUT_JS} ({os.path.getsize(OUT_JS) / 1024:.0f} KB)')


def ref():
    """Per shipped model: input PNGs (cur, prv) + PyTorch output PNG + bicubic + HR, from validation sample 0."""
    od = os.path.join(RUNS, 'ref')
    os.makedirs(od, exist_ok=True)
    manifest = []
    for band, tier, ck in SHIP:
        net, d = load_net(ck)
        va = Val(d['S'])
        k = 3 % va.lr.shape[0]
        lr = va.lr[k:k + 1].to(dev)
        with torch.no_grad():
            if net.R:  # runtime: frame 1 = (prv, prv) with zero hidden state, frame 2 = (cur, prv) with frame 1's features
                _, h1 = net(torch.cat([lr[:, 3:], lr[:, 3:]], 1), None, return_hidden=True)
                out = net(lr, h1).clamp(0, 1)
            else:
                out = net(lr).clamp(0, 1)
            bic = F.interpolate(lr[:, :3], scale_factor=d['S'], mode='bicubic', align_corners=False).clamp(0, 1)
        sv = lambda t, fn: Image.fromarray((t[0].permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)).save(os.path.join(od, fn))
        tag = f'{band}_{tier}'
        sv(lr[:, :3], f'{tag}_cur.png'); sv(lr[:, 3:], f'{tag}_prv.png'); sv(out, f'{tag}_ref.png')
        sv(bic, f'{tag}_bic.png'); sv(va.hr[k:k + 1], f'{tag}_hr.png')
        manifest.append({'id': f'u4k-{band}-{tier}', 'tag': tag})
    json.dump(manifest, open(os.path.join(od, 'manifest.json'), 'w'))
    print('refs in', od)


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if cmd == 'all':
        run([c[0] for c in SUITE]); export(); ref()
    elif cmd == 'band':
        run(sys.argv[2:])
    elif cmd == 'gan':
        names = sys.argv[2:]
        for cfg in SUITE:
            if cfg[0] in names:
                bank, va = Bank(cfg[3]), Val(cfg[3])
                gan_phase(cfg, bank, va)
                del bank
    elif cmd == 'rec':
        iters = int(os.environ.get('U4K_REC_IT', '4000'))
        for cfg in SUITE:
            if cfg[0] in sys.argv[2:]:
                train_rec(cfg, iters)
                if dev.type == 'mps':
                    torch.mps.empty_cache()
    elif cmd == 'export':
        export()
    elif cmd == 'ref':
        ref()
