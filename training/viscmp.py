import sys, numpy as np, torch, torch.nn.functional as F
from PIL import Image, ImageDraw
from ffgrab import frames
from extract import encode_decode_lr
import train_v4 as T
ck, S, out, f0 = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
raw = frames('data/src/hr401.mp4', f0, 2, 3840, 2160, threads=4)
lw, lh = 3840 // S, 2160 // S
lr = encode_decode_lr(raw, lw, lh, 24, 'bicubic')
x = torch.from_numpy(np.concatenate([lr[1], lr[0]], 2)).permute(2, 0, 1)[None].float().div(255).to(T.dev)
net, d = T.load_net(ck) if ck != '-' else (None, None)
with torch.no_grad():
    bic = F.interpolate(x[:, :3], scale_factor=S, mode='bicubic', align_corners=False).clamp(0, 1)
    o = net(x).clamp(0, 1) if net else bic
hr = torch.from_numpy(raw[1]).permute(2, 0, 1)[None].float().div(255).to(T.dev)
# most detailed 512x512 crop
g = (hr[0].mean(0)[1:, :] - hr[0].mean(0)[:-1, :]).abs()
gp = F.avg_pool2d(g[None, None, :2159 // 512 * 512, :3840 // 512 * 512], 512)[0, 0]
iy, ix = divmod(int(gp.argmax()), gp.shape[1]); y, xx = iy * 512, ix * 512
c = lambda t: (t[0, :, y:y + 512, xx:xx + 512].permute(1, 2, 0).cpu().numpy() * 255 + .5).astype(np.uint8)
im = np.concatenate([c(bic), c(o), c(hr)], 1)
Image.fromarray(im).save(out)
ps = lambda a: float(10 * torch.log10(1 / F.mse_loss(a, hr)))
print(f'crop y={y} x={xx}  psnr bic={ps(bic):.2f} net={ps(o):.2f}  (panels: bicubic | net | real 4K)')
