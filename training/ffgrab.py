"""Decode exact frames from the downloaded streams with ffmpeg, converted to RGB the way the browser does."""
import subprocess, numpy as np
FPS_N, FPS_D = 30000, 1001
VF = {'709': 'scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=bilinear+accurate_rnd+full_chroma_int,format=rgb24'}  # bit-exact (73-75 dB) vs Chromium's canvas grab of the same AV1 frame


def frames(path, f0, n, w, h, vf='709', threads=0):
    """frames f0..f0+n-1 (display order) as uint8 [n,h,w,3]"""
    t = (f0 - 0.25) * FPS_D / FPS_N  # just before frame f0's pts: ffmpeg's accurate seek starts at the first pts >= t
    cmd = ['ffmpeg', '-v', 'error', '-threads', str(threads), '-ss', f'{max(t, 0):.6f}', '-i', path, '-frames:v', str(n),
           '-vf', VF[vf], '-f', 'rawvideo', '-']
    b = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(b, np.uint8).reshape(-1, h, w, 3)
