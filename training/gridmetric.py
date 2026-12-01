import torch, torch.nn.functional as F


def grid(x, S=6, c=24):
    """RMS (in 8-bit levels) of the high-pass component that repeats with the S-px sub-pixel period, phase-averaged over
    c x c LR-cell windows so real content cancels and only a fixed sub-pixel pattern (checkerboard/dot grid) survives."""
    k = torch.ones(1, 1, S + 1, S + 1, device=x.device) / (S + 1) ** 2
    B, C, H, W = x.shape
    pl = S // 2
    pr = S - pl
    hp = x - F.conv2d(F.pad(x.reshape(B * C, 1, H, W), (pl, pr, pl, pr), mode='replicate'), k).reshape(B, C, H, W)
    c = max(1, min(c, H // S, W // S))
    h, w = H // (S * c), W // (S * c)
    p = hp[..., :h * S * c, :w * S * c].reshape(B, C, h, c, S, w, c, S).mean((3, 6))
    return (p ** 2).mean().sqrt() * 255
