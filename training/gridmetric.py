import torch, torch.nn.functional as F


def grid(x, S=6, c=24):
    """RMS (in 8-bit levels) of the high-pass component that repeats with the 6-px sub-pixel period, phase-averaged over
    c x c LR-cell windows so real content cancels and only a fixed sub-pixel pattern (checkerboard/dot grid) survives."""
    k = torch.ones(1, 1, S + 1, S + 1, device=x.device) / (S + 1) ** 2
    B, C, H, W = x.shape
    hp = x - F.conv2d(F.pad(x.reshape(B * C, 1, H, W), (S // 2,) * 4, mode='replicate'), k).reshape(B, C, H, W)
    h, w = H // (S * c), W // (S * c)
    p = hp[..., :h * S * c, :w * S * c].reshape(B, C, h, c, S, w, c, S).mean((3, 6))
    return (p ** 2).mean().sqrt() * 255
