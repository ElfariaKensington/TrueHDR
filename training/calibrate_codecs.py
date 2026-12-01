"""Match synthetic LR compression to YouTube's real streams, per resolution.
For frames k of the 4K master (data/src/hr401.mp4) and YouTube's own AV1 stream at that resolution (lr39x.mp4,
same video, frame-aligned): ref = 4K area-downscaled to the LR size. PSNR(YouTube LR, ref) is the target;
for each codec and CRF, PSNR(encode(ref clip), ref) on the inter frame shows which CRF matches.

  python3 calibrate_codecs.py
"""
import os, subprocess, numpy as np
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from ffgrab import frames, VF

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'src')
RES = {396: (640, 360), 397: (854, 480), 398: (1280, 720), 399: (1920, 1080), 400: (2560, 1440)}
GRID = {'av1': [30, 36, 42, 48, 54], 'vp9': [28, 34, 40, 46, 52], 'x264': [20, 24, 28, 32, 36]}
KS = [int(4494 * f * 29.97) for f in (0.12, 0.25, 0.38, 0.5, 0.62, 0.75, 0.88)]


def psnr(a, b):
    m = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * np.log10(255 ** 2 / max(m, 1e-9))


def encode(seq, codec, crf):
    _, h, w, _ = seq.shape
    venc = {'av1': ['-c:v', 'libsvtav1', '-preset', '10', '-crf', str(crf), '-svtav1-params', 'lp=1'],
            'vp9': ['-c:v', 'libvpx-vp9', '-deadline', 'realtime', '-cpu-used', '8', '-crf', str(crf), '-b:v', '0', '-threads', '1'],
            'x264': ['-c:v', 'libx264', '-preset', 'ultrafast', '-crf', str(crf), '-threads', '1']}[codec]
    enc = subprocess.run(['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', '30000/1001', '-i', '-',
                          '-vf', 'scale=out_color_matrix=bt709:out_range=tv', *venc, '-pix_fmt', 'yuv420p',
                          '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', '-f', 'matroska', '-'],
                         input=seq.tobytes(), capture_output=True)
    dec = subprocess.run(['ffmpeg', '-v', 'error', '-f', 'matroska', '-i', '-', '-vf', VF['709'], '-f', 'rawvideo', '-'],
                         input=enc.stdout, capture_output=True)
    return np.frombuffer(dec.stdout, np.uint8).reshape(-1, h, w, 3)


def one(args):
    fmt, k = args
    w, h = RES[fmt]
    hr = frames(os.path.join(D, 'hr401.mp4'), k - 2, 3, 3840, 2160, threads=2)
    ref = np.stack([np.asarray(Image.fromarray(f).resize((w, h), Image.Resampling.BOX)) for f in hr])
    yt = frames(os.path.join(D, f'lr{fmt}.mp4'), k, 1, w, h, threads=2)[0]
    out = {'yt': psnr(yt, ref[2])}
    for codec, crfs in GRID.items():
        for c in crfs:
            dec = encode(ref, codec, c)
            out[(codec, c)] = psnr(dec[2], ref[2]) if len(dec) == 3 else float('nan')
    return fmt, out


if __name__ == '__main__':
    jobs = [(fmt, k) for fmt in RES for k in KS]
    acc = {}
    with ThreadPoolExecutor(10) as ex:
        for fmt, out in ex.map(one, jobs):
            for key, v in out.items():
                acc.setdefault(fmt, {}).setdefault(key, []).append(v)
    for fmt in RES:
        a = acc[fmt]
        yt = np.nanmean(a['yt'])
        line = [f'{RES[fmt][1]}p YouTube {yt:.2f} dB |']
        for codec, crfs in GRID.items():
            line.append(codec + ' ' + ' '.join(f'{c}:{np.nanmean(a[(codec, c)]):.1f}' for c in crfs))
        print(' '.join(line), flush=True)
