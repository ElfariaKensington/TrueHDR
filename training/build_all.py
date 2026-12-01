"""High-speed GPU-resident multi-scale trainer + exporter for TrueHDR u4k-net (360p-1440p -> 4K).
1. Builds crisp Nyquist-4K temporal pairs encoded with libx264 -preset veryfast (CABAC + deblock + subpixel ME)
   and merges them with real multi-frame video crops on disk.
2. Keeps uint8 patch banks resident on Apple Silicon MPS for ~100 iters/sec zero-CPU-copy batching.
3. Trains supervised + PatchGAN stages for all resolution bands (s6, s4, s3, s2, s2h) and exports extension/sr-models.js.
"""
import base64, json, os, subprocess, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from ffgrab import VF
from gridmetric import grid

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
RUNS = os.path.join(HERE, 'runs')
dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

SUITE = [
    # (name, band, tier, S, C, L, patch, max_pixels, sup_iters, gan_iters, usm)
    ('s6_q',  's6',  'quality', 6, 16, 6, 32,  280000, 2200, 400, 0.22),
    ('s6_f',  's6',  'fast',    6, 12, 4, 32,  280000, 1600, 200, 0.18),
    ('s4_q',  's4',  'quality', 4, 16, 5, 40,  520000, 2200, 400, 0.22),
    ('s4_f',  's4',  'fast',    4, 12, 3, 40,  520000, 1600, 200, 0.18),
    ('s3_q',  's3',  'quality', 3, 16, 4, 48, 1100000, 2400, 450, 0.24),
    ('s3_f',  's3',  'fast',    3, 12, 3, 48, 1100000, 1600, 200, 0.18),
    ('s2_q',  's2',  'quality', 2, 12, 3, 64, 2800000, 2600, 500, 0.25),
    ('s2_f',  's2',  'fast',    2,  8, 2, 64, 2800000, 2000, 350, 0.20),
    ('s2h_f', 's2h', 'fast',    2,  8, 1, 64, 5200000, 1600, 200, 0.18),
]

CRF_TIERS = {
    6: (25, 31),
    4: (24, 30),
    3: (22, 28),
    2: (19, 26),
}


def encode_gop2_veryfast(frames_rgb, lw, lh, crf, flags='bicubic'):
    _, sh, sw, _ = frames_rgb.shape
    enc = subprocess.Popen(
        ['ffmpeg', '-v', 'error', '-threads', '6', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{sw}x{sh}', '-r', '30',
         '-i', '-', '-vf', f'scale={lw}:{lh}:flags={flags},scale=out_color_matrix=bt709:out_range=tv',
         '-c:v', 'libx264', '-preset', 'veryfast', '-bf', '0', '-g', '2', '-sc_threshold', '0',
         '-crf', str(crf), '-pix_fmt', 'yuv420p',
         '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', '-f', 'nut', '-'],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    h264_bytes, _ = enc.communicate(frames_rgb.tobytes())
    dec = subprocess.run(
        ['ffmpeg', '-v', 'error', '-threads', '4', '-f', 'nut', '-i', '-', '-vf', VF['709'], '-f', 'rawvideo', '-'],
        input=h264_bytes, capture_output=True, check=True
    )
    return np.frombuffer(dec.stdout, np.uint8).reshape(-1, lh, lw, 3)


def build_gpu_banks(n_scenes=420, n_val=24):
    t0 = time.time()
    hr_mmap = np.load(os.path.join(DATA, 'crops', 'hr.npy'), mmap_mode='r')
    total_src = hr_mmap.shape[0]
    rng = np.random.default_rng(2026)

    cand_idx = np.linspace(0, total_src - 1, (n_scenes + n_val) * 3, dtype=int)
    scored = []
    for idx in cand_idx:
        patch = hr_mmap[idx, ::8, ::8].astype(np.int16)
        g = float(np.abs(np.diff(patch, axis=1)).mean() + np.abs(np.diff(patch, axis=0)).mean())
        scored.append((g, int(idx)))
    scored.sort(reverse=True)
    n_tot = n_scenes + n_val
    n_hi = int(n_tot * 0.85)
    chosen = [idx for _, idx in scored[:n_hi]] + [idx for _, idx in scored[n_hi:n_hi + (n_tot - n_hi) * 3:3]][:n_tot - n_hi]
    rng.shuffle(chosen)

    W_HR = 384
    WIN = 540

    def make_pair(k_idx):
        i, src_i = k_idx
        raw = hr_mmap[src_i]
        lrng = np.random.default_rng(70000 + i)
        cx, cy = 18, 18
        if lrng.random() < 0.20:
            dx, dy = 0, 0
        else:
            dx = int(lrng.integers(-8, 9))
            dy = int(lrng.integers(-8, 9))
        cur_big = Image.fromarray(raw[cy:cy + WIN, cx:cx + WIN]).resize((W_HR, W_HR), Image.Resampling.LANCZOS)
        prv_big = Image.fromarray(raw[cy + dy:cy + dy + WIN, cx + dx:cx + dx + WIN]).resize((W_HR, W_HR), Image.Resampling.LANCZOS)
        return np.asarray(prv_big, dtype=np.uint8), np.asarray(cur_big, dtype=np.uint8)

    with ThreadPoolExecutor(8) as ex:
        pairs = list(ex.map(make_pair, enumerate(chosen)))

    seq = np.empty((2 * n_tot, W_HR, W_HR, 3), dtype=np.uint8)
    for i, (prv, cur) in enumerate(pairs):
        seq[2 * i] = prv
        seq[2 * i + 1] = cur
    hr_cur = seq[1::2]
    print(f'built {n_tot} Nyquist-4K pairs in {time.time() - t0:.1f}s', flush=True)

    banks = {}
    half = n_scenes // 2
    patch_for_s = {6: 32, 4: 40, 3: 48, 2: 64}
    for S in (6, 4, 3, 2):
        ts = time.time()
        lw = W_HR // S
        p = patch_for_s[S]
        crf_lo, crf_hi = CRF_TIERS[S]
        dec_a = encode_gop2_veryfast(seq[:2 * half], lw, lw, crf_lo, 'bicubic')
        dec_b = encode_gop2_veryfast(seq[2 * half:2 * n_scenes], lw, lw, crf_hi, 'area')
        dec_v = encode_gop2_veryfast(seq[2 * n_scenes:], lw, lw, (crf_lo + crf_hi) // 2, 'bicubic')

        tr_lr_full = np.concatenate([
            np.concatenate([dec_a[1::2], dec_a[0::2]], 3),
            np.concatenate([dec_b[1::2], dec_b[0::2]], 3),
        ], 0)
        tr_hr_full = hr_cur[:n_scenes]

        # Pre-slice 4 random crops per scene + flip augmentations into a contiguous tensor [M, C, P, P]
        crops_lr, crops_hr = [], []
        crng = np.random.default_rng(300 + S)
        for i in range(n_scenes):
            for _ in range(4):
                y = int(crng.integers(0, lw - p + 1)) if lw > p else 0
                x = int(crng.integers(0, lw - p + 1)) if lw > p else 0
                lc = tr_lr_full[i, y:y + p, x:x + p].copy()
                hc = tr_hr_full[i, y * S:(y + p) * S, x * S:(x + p) * S].copy()
                if crng.random() < 0.15:
                    lc[..., 3:] = lc[..., :3]
                if crng.random() < 0.5:
                    lc, hc = lc[:, ::-1].copy(), hc[:, ::-1].copy()
                if crng.random() < 0.5:
                    lc, hc = lc[::-1, :].copy(), hc[::-1, :].copy()
                crops_lr.append(lc)
                crops_hr.append(hc)

        # Also merge real multi-frame H.264 crops from data/crops_s{S}/lr.npy if compatible
        disk_lr_p = os.path.join(DATA, f'crops_s{S}', 'lr.npy')
        disk_hr_p = os.path.join(DATA, f'crops_s{S}', 'hr.npy')
        if os.path.exists(disk_lr_p) and os.path.exists(disk_hr_p):
            dlr = np.load(disk_lr_p, mmap_mode='r')
            dhr = np.load(disk_hr_p, mmap_mode='r')
            n_d = min(720, dlr.shape[0])
            dp = dlr.shape[1]
            if dp >= p and dhr.shape[1] == dp * S:
                for i in range(0, n_d, 2):
                    y = int(crng.integers(0, dp - p + 1)) if dp > p else 0
                    x = int(crng.integers(0, dp - p + 1)) if dp > p else 0
                    lc = np.array(dlr[i, y:y + p, x:x + p], copy=True)
                    hc = np.array(dhr[i, y * S:(y + p) * S, x * S:(x + p) * S], copy=True)
                    if lc.max() > 0:
                        crops_lr.append(lc)
                        crops_hr.append(hc)

        lr_bank = torch.from_numpy(np.stack(crops_lr)).permute(0, 3, 1, 2).contiguous().to(dev)  # uint8 on MPS!
        hr_bank = torch.from_numpy(np.stack(crops_hr)).permute(0, 3, 1, 2).contiguous().to(dev)  # uint8 on MPS!

        va_lr = np.concatenate([dec_v[1::2], dec_v[0::2]], 3)
        va_hr = hr_cur[n_scenes:]
        od = os.path.join(DATA, f'crops_s{S}')
        os.makedirs(od, exist_ok=True)
        np.save(os.path.join(od, 'val_lr.npy'), va_lr)
        np.save(os.path.join(od, 'val_hr.npy'), va_hr)
        json.dump({'scale': S, 'count': int(lr_bank.shape[0]), 'val_count': n_val, 'P': p}, open(os.path.join(od, 'meta.json'), 'w'))

        va_lr_t = torch.from_numpy(va_lr).permute(0, 3, 1, 2).to(dev, dtype=torch.float32).div_(255.0)
        va_hr_t = torch.from_numpy(va_hr).permute(0, 3, 1, 2).to(dev, dtype=torch.float32).div_(255.0)
        banks[S] = (lr_bank, hr_bank, va_lr_t, va_hr_t, va_lr, va_hr)
        print(f'[s{S}] MPS bank ready: {lr_bank.shape[0]} patches ({p}x{p} -> {p*S}x{p*S}) in {time.time() - ts:.1f}s', flush=True)
    return banks


class Net(nn.Module):
    def __init__(self, C=16, L=4, S=3):
        super().__init__()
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
    def __init__(self, c=32):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.n = nn.Sequential(
            sn(nn.Conv2d(3, c, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(c, c * 2, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(c * 2, c * 4, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(c * 4, 1, 3, 1, 1)),
        )

    def forward(self, x):
        return self.n(x * 2 - 1)


def detail_target(hr, amount=0.22):
    if amount <= 0:
        return hr
    b3 = F.avg_pool2d(F.pad(hr, (1, 1, 1, 1), mode='replicate'), 3, 1)
    b7 = F.avg_pool2d(F.pad(b3, (2, 2, 2, 2), mode='replicate'), 5, 1)
    fine = hr - b3
    mid = b3 - b7
    mag = fine.abs().amax(dim=1, keepdim=True)
    gate = ((mag - 0.005) / 0.018).clamp(0.0, 1.0)
    hi = F.max_pool2d(F.pad(hr, (2, 2, 2, 2), mode='replicate'), 5, 1)
    lo = -F.max_pool2d(F.pad(-hr, (2, 2, 2, 2), mode='replicate'), 5, 1)
    boosted = hr + amount * gate * (1.30 * fine + 0.45 * mid)
    return torch.min(torch.max(boosted, lo - 0.008), hi + 0.008).clamp(0.0, 1.0)


def charb(a, b):
    return torch.sqrt((a - b) ** 2 + 1e-6).mean()


def grad_loss(a, b):
    ga = (a[..., 1:, :] - a[..., :-1, :], a[..., :, 1:] - a[..., :, :-1],
          a[..., 1:, 1:] - a[..., :-1, :-1], a[..., 1:, :-1] - a[..., :-1, 1:])
    gb = (b[..., 1:, :] - b[..., :-1, :], b[..., :, 1:] - b[..., :, :-1],
          b[..., 1:, 1:] - b[..., :-1, :-1], b[..., 1:, :-1] - b[..., :-1, 1:])
    return sum(w * (x - y).abs().mean() for w, x, y in zip((1.0, 1.0, 0.5, 0.5), ga, gb))


def multiscale_hp_loss(a, b):
    total = 0.0
    ca, cb = a, b
    for w in (0.55, 0.30, 0.15):
        ba = F.avg_pool2d(F.pad(ca, (1, 1, 1, 1), mode='replicate'), 3, 1)
        bb = F.avg_pool2d(F.pad(cb, (1, 1, 1, 1), mode='replicate'), 3, 1)
        total = total + w * charb(ca - ba, cb - bb)
        ca, cb = F.avg_pool2d(ca, 2), F.avg_pool2d(cb, 2)
    return total


def subpixel_tv_grid(x, hr, S):
    k = torch.ones(1, 1, S + 1, S + 1, device=x.device) / (S + 1) ** 2
    B, C, H, W = x.shape
    pl = S // 2
    pr = S - pl
    hp_x = x - F.conv2d(F.pad(x.reshape(B * C, 1, H, W), (pl, pr, pl, pr), mode='replicate'), k).reshape(B, C, H, W)
    hp_h = hr - F.conv2d(F.pad(hr.reshape(B * C, 1, H, W), (pl, pr, pl, pr), mode='replicate'), k).reshape(B, C, H, W)
    px = hp_x.reshape(B, C, H // S, S, W // S, S).mean((2, 4))
    ph = hp_h.reshape(B, C, H // S, S, W // S, S).mean((2, 4))
    return (px - ph).abs().mean()


@torch.no_grad()
def evaluate_gpu(net, va_lr_t, va_hr_t):
    S = net.S
    out = net(va_lr_t).clamp(0, 1)
    bic = F.interpolate(va_lr_t[:, :3], scale_factor=S, mode='bicubic', align_corners=False).clamp(0, 1)
    mse_net = ((out - va_hr_t) ** 2).mean().clamp(min=1e-12)
    mse_bic = ((bic - va_hr_t) ** 2).mean().clamp(min=1e-12)
    psnr_net = float((10.0 * torch.log10(1.0 / mse_net)).item())
    psnr_bic = float((10.0 * torch.log10(1.0 / mse_bic)).item())
    ge = lambda t: (t[..., 1:, :] - t[..., :-1, :]).abs().mean() + (t[..., :, 1:] - t[..., :, :-1]).abs().mean()
    g_hr = ge(va_hr_t)
    c_win = max(4, min(20, out.shape[-1] // (S * 2)))
    return {
        'net': round(psnr_net, 3),
        'bic': round(psnr_bic, 3),
        'net_sharp': round(float((ge(out) / g_hr).item()), 3),
        'bic_sharp': round(float((ge(bic) / g_hr).item()), 3),
        'net_grid': round(float(grid(out, S=S, c=c_win).item()), 3),
        'hr_grid': round(float(grid(va_hr_t, S=S, c=c_win).item()), 3),
    }


def ckpt(name):
    return os.path.join(RUNS, name + '.pt')


def train_and_gan(cfg, banks):
    name, band, tier, S, C, L, patch, max_px, sup_it, gan_it, usm = cfg
    lr_bank, hr_bank, va_lr_t, va_hr_t, _, _ = banks[S]
    M = lr_bank.shape[0]
    os.makedirs(RUNS, exist_ok=True)

    torch.manual_seed(100 + S * 10 + C + L)
    net = Net(C, L, S).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1.8e-3, betas=(0.9, 0.99), weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.8e-3, total_steps=sup_it, pct_start=0.06, final_div_factor=100)
    t0 = time.time()
    best_sd, best_ev, best_score = None, None, -1e9

    # Supervised stage: first 70% pure faithful HR reconstruction (+PSNR & deblocking), last 30% blends crisp micro-contrast target
    for it in range(1, sup_it + 1):
        idx = torch.randint(0, M, (16,), device=dev)
        lr_b = lr_bank.index_select(0, idx).float().mul_(1.0 / 255.0)
        hr_b = hr_bank.index_select(0, idx).float().mul_(1.0 / 255.0)
        tgt = detail_target(hr_b, usm if it > int(sup_it * 0.65) else 0.06)
        out = net(lr_b)
        low = charb(F.avg_pool2d(out, S), F.avg_pool2d(hr_b, S))
        loss = 0.65 * charb(out, tgt) + 0.35 * low + 0.70 * grad_loss(out, tgt) + 0.50 * multiscale_hp_loss(out, tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if it % 400 == 0 or it == sup_it:
            net.eval()
            ev = evaluate_gpu(net, va_lr_t, va_hr_t)
            net.train()
            score = ev['net'] + 3.5 * min(ev['net_sharp'], 1.05)
            if score > best_score:
                best_score, best_ev = score, ev
                best_sd = {k: v.cpu().clone() for k, v in net.state_dict().items()}
    torch.save({'S': S, 'C': C, 'L': L, 'sd': best_sd, 'eval': best_ev, 'it': sup_it}, ckpt(name))
    print(f'[SUP {name:5s}] S={S} C={C:2d} L={L} {best_ev} ({time.time() - t0:.1f}s)', flush=True)

    if gan_it > 0:
        net.load_state_dict(best_sd)
        net.train()
        D = Disc().to(dev)
        og = torch.optim.Adam(net.parameters(), lr=6e-5, betas=(0.5, 0.99))
        od = torch.optim.Adam(D.parameters(), lr=1.2e-4, betas=(0.5, 0.99))
        tg = time.time()
        gan_best_sd, gan_best_ev = best_sd, best_ev
        gan_best_score = best_ev['net'] + 5.5 * min(best_ev['net_sharp'], 1.06)
        min_psnr = best_ev['bic'] - 0.15

        for it in range(1, gan_it + 1):
            idx = torch.randint(0, M, (16,), device=dev)
            lr_b = lr_bank.index_select(0, idx).float().mul_(1.0 / 255.0)
            hr_b = hr_bank.index_select(0, idx).float().mul_(1.0 / 255.0)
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
            loss = (0.40 * charb(fake, tgt) + 1.00 * low + 0.03 * lg + 0.85 * grad_loss(fake, tgt)
                    + 0.60 * multiscale_hp_loss(fake, tgt) + 2.5 * subpixel_tv_grid(fake, hr_b, S) + 0.60 * t_lock)
            og.zero_grad(set_to_none=True)
            loss.backward()
            og.step()
            if it % 100 == 0 or it == gan_it:
                net.eval()
                ev = evaluate_gpu(net, va_lr_t, va_hr_t)
                net.train()
                grid_pen = 4.0 * max(0.0, ev['net_grid'] - ev['hr_grid'] - 0.08)
                score = ev['net'] + 5.5 * min(ev['net_sharp'], 1.06) - grid_pen
                if score > gan_best_score and ev['net'] >= min_psnr:
                    gan_best_score, gan_best_ev = score, ev
                    gan_best_sd = {k: v.cpu().clone() for k, v in net.state_dict().items()}
        out_name = name + '_gan'
        torch.save({'S': S, 'C': C, 'L': L, 'sd': gan_best_sd, 'eval': gan_best_ev, 'it': gan_it}, ckpt(out_name))
        print(f'[GAN {out_name:9s}] {gan_best_ev} ({time.time() - tg:.1f}s)', flush=True)
        return out_name
    return name


def pack_entry(ckpt_name, band, tier, max_pixels):
    d = torch.load(ckpt(ckpt_name), map_location='cpu')
    sd = {k: v.float() for k, v in d['sd'].items()}
    S, C, L = d['S'], d['C'], d['L']
    names = (['head.weight', 'head.bias']
             + [f'body.{i}.{t}' for i in range(L) for t in ('weight', 'bias')]
             + ['tail.weight', 'tail.bias'])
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


@torch.no_grad()
def export_and_refs(final_map, banks):
    entries = []
    os.makedirs(os.path.join(RUNS, 'par'), exist_ok=True)
    for name, band, tier, S, C, L, patch, max_px, _, _, _ in SUITE:
        ck = final_map[name]
        entries.append(pack_entry(ck, band, tier, max_px))
        d = torch.load(ckpt(ck), map_location='cpu')
        net = Net(d['C'], d['L'], d['S']).to(dev).eval()
        net.load_state_dict(d['sd'])
        for prm in net.parameters():
            prm.data = prm.data.half().float()
        _, _, _, _, va_lr, va_hr = banks[S]
        lr0, hr0 = va_lr[0], va_hr[0]
        Image.fromarray(lr0[..., :3]).save(os.path.join(RUNS, 'par', f's{S}_cur.png'))
        Image.fromarray(lr0[..., 3:]).save(os.path.join(RUNS, 'par', f's{S}_prev.png'))
        lr_t = torch.from_numpy(lr0).permute(2, 0, 1)[None].to(dev, dtype=torch.float32).div_(255.0)
        out = net(lr_t).clamp(0, 1)
        img = (out[0].permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
        Image.fromarray(img).save(os.path.join(RUNS, 'par', f'ref_{band}_{tier}.png'))
        if tier == 'quality':
            bic = F.interpolate(lr_t[:, :3], scale_factor=S, mode='bicubic', align_corners=False).clamp(0, 1)
            bic_img = (bic[0].permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
            Image.fromarray(np.concatenate([bic_img, img, hr0], 1)).save(os.path.join(RUNS, f'cmp_{band}.png'))

    ck_s2h_q = final_map['s2_f']
    entries.append(pack_entry(ck_s2h_q, 's2h', 'quality', 5200000))
    d = torch.load(ckpt(ck_s2h_q), map_location='cpu')
    net = Net(d['C'], d['L'], d['S']).to(dev).eval()
    net.load_state_dict(d['sd'])
    for prm in net.parameters():
        prm.data = prm.data.half().float()
    lr0 = banks[2][4][0]
    lr_t = torch.from_numpy(lr0).permute(2, 0, 1)[None].to(dev, dtype=torch.float32).div_(255.0)
    img = (net(lr_t).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
    Image.fromarray(img).save(os.path.join(RUNS, 'par', 'ref_s2h_quality.png'))

    entries.sort(key=lambda m: (m['maxSourcePixels'], 0 if m['tier'] == 'quality' else 1))
    p = os.path.join(HERE, '..', 'extension', 'sr-models.js')
    with open(p, 'w') as f:
        f.write('// TrueHDR multi-scale temporal super-resolution weights (360p-1440p -> 4K, docs/SR_SPEC.md).\n'
                '// Generated by training/build_all.py; do not edit.\n'
                'globalThis.__TRUEHDR_SR_MODELS__ = [];\n')
        for m in entries:
            f.write(f'globalThis.__TRUEHDR_SR_MODELS__.push({json.dumps(m, separators=(",", ":"))});\n')
    print(f'ALL_MODELS_EXPORTED {os.path.normpath(p)} {os.path.getsize(p)} bytes', flush=True)


if __name__ == '__main__':
    t_start = time.time()
    banks = build_gpu_banks(420, 24)
    final_map = {}
    for cfg in SUITE:
        final_map[cfg[0]] = train_and_gan(cfg, banks)
    export_and_refs(final_map, banks)
    print(f'TOTAL_TIME {time.time() - t_start:.1f}s', flush=True)
