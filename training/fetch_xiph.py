"""Fetch pristine 4K HR frame pairs from the Netflix test sequences on media.xiph.org (lossless y4m, 4096x2160,
10-bit 4:2:0, BT.709, 60 fps) with HTTP range requests — only the frames we need, never the 32 GB files.

  python3 fetch_xiph.py --pairs 15 --jobs 4        -> data/src/xiph/<seq>/<k>_a.png, <k>_b.png  (3840x2160 RGB8)

Frame k and k+1 of each pair are consecutive (temporal input for the net). Pairs are spread evenly over the sequence.
"""
import argparse, os, subprocess, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = 'https://media.xiph.org/video/derf/'
SEQS = ['Chimera/Netflix_Aerial', 'Chimera/Netflix_BarScene', 'Chimera/Netflix_Dancers', 'Chimera/Netflix_DinnerScene',
        'Chimera/Netflix_DrivingPOV', 'Chimera/Netflix_PierSeaside', 'Chimera/Netflix_RollerCoaster',
        'Chimera/Netflix_ToddlerFountain', 'Chimera/Netflix_WindAndNature', 'ElFuente/Netflix_Boat',
        'ElFuente/Netflix_BoxingPractice', 'ElFuente/Netflix_Crosswalk', 'ElFuente/Netflix_FoodMarket2',
        'ElFuente/Netflix_FoodMarket', 'ElFuente/Netflix_Narrator', 'ElFuente/Netflix_RitualDance',
        'ElFuente/Netflix_SquareAndTimelapse', 'ElFuente/Netflix_Tango', 'ElFuente/Netflix_TunnelFlag']
W, H = 4096, 2160
FS = W * H * 3  # yuv420p10le: (1 + 0.5) planes x 2 bytes
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'src', 'xiph')
VF = ('crop=3840:2160,scale=in_color_matrix=bt709:in_range=tv:out_range=pc:'
      'flags=bilinear+accurate_rnd+full_chroma_int,format=rgb24')


def rng_get(url, a, b):
    req = urllib.request.Request(url, headers={'Range': f'bytes={a}-{b}'})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def size_of(url):
    with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=60) as r:
        return int(r.headers['Content-Length'])


def to_png(raw, path):
    p = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', '-s', f'{W}x{H}',
                        '-i', '-', '-vf', VF, '-frames:v', '1', path], input=raw, capture_output=True)
    if p.returncode:
        raise RuntimeError(p.stderr.decode()[-300:])


def fetch_seq(seq, pairs):
    name = seq.split('/')[-1]
    url = f'{BASE}{seq}_4096x2160_60fps_10bit_420.y4m'
    od = os.path.join(OUT, name)
    os.makedirs(od, exist_ok=True)
    head = rng_get(url, 0, 511)
    hl = head.index(b'\n') + 1
    if b'W4096' not in head[:hl] or b'H2160' not in head[:hl]:
        return f'{name}: unexpected header {head[:hl]!r}'
    fl = head[hl:].index(b'\n') + 1  # "FRAME\n" (plus any params)
    step = fl + FS
    n = (size_of(url) - hl) // step
    done = 0
    for i in range(pairs):
        k = int((i + 0.5) * (n - 1) / pairs)
        pa, pb = os.path.join(od, f'{k:05d}_a.png'), os.path.join(od, f'{k:05d}_b.png')
        if os.path.exists(pa) and os.path.exists(pb):
            done += 1
            continue
        off = hl + k * step
        blob = rng_get(url, off, off + 2 * step - 1)
        if blob[:5] != b'FRAME' or blob[step:step + 5] != b'FRAME':
            return f'{name}: frame marker mismatch at k={k}'
        to_png(blob[fl:fl + FS], pa)
        to_png(blob[step + fl:step + fl + FS], pb)
        done += 1
    return f'{name}: {done} pairs (of {n} frames)'


def fetch_runs(seq, positions, T):
    """T consecutive frames at `positions` evenly spaced points -> data/src/xiph_seq/<scene>/<k>_<j>.png (recurrent training)."""
    name = seq.split('/')[-1]
    url = f'{BASE}{seq}_4096x2160_60fps_10bit_420.y4m'
    od = os.path.join(os.path.dirname(OUT), 'xiph_seq', name)
    os.makedirs(od, exist_ok=True)
    head = rng_get(url, 0, 511)
    hl = head.index(b'\n') + 1
    fl = head[hl:].index(b'\n') + 1
    step = fl + FS
    n = (size_of(url) - hl) // step
    for i in range(positions):
        k = int((i + 0.5) * (n - T) / positions)
        if all(os.path.exists(os.path.join(od, f'{k:05d}_{j}.png')) for j in range(T)):
            continue
        off = hl + k * step
        blob = rng_get(url, off, off + T * step - 1)
        for j in range(T):
            if blob[j * step:j * step + 5] != b'FRAME':
                return f'{name}: frame marker mismatch at k={k}+{j}'
            to_png(blob[j * step + fl:j * step + fl + FS], os.path.join(od, f'{k:05d}_{j}.png'))
    return f'{name}: {positions} runs x {T} frames'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', type=int, default=15)
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--runs', type=int, default=0, help='consecutive-frame runs per scene (recurrent data); 0 = pairs mode')
    ap.add_argument('--T', type=int, default=5)
    a = ap.parse_args()
    with ThreadPoolExecutor(a.jobs) as ex:
        fn = (lambda s: fetch_runs(s, a.runs, a.T)) if a.runs else (lambda s: fetch_seq(s, a.pairs))
        for r in ex.map(fn, SEQS):
            print(r, flush=True)
