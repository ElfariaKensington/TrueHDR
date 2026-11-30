# u4k-net training (`extension/sr-models.js`)

All commands from `training/`, `python3` with torch (MPS), numpy, pillow; ffmpeg + yt-dlp on PATH.
Data and checkpoints live in `data/` and `runs/` (gitignored).

1. Streams: `yt-dlp -f 396 -o data/src/lr396.mp4 <url>` (AV1 360p, the stream browsers play) and
   `-f 401 -o data/src/hr401.mp4` (AV1 2160p). Current data: https://www.youtube.com/watch?v=WwA_7QyqtGI (29.97 fps).
2. Held-out frames: `data/npy` (31 val frames, captured in-browser, `python3 train.py prep` rebuilds them from
   `data/{lr,lrprev,hr}/*.png`). The alignment filter keeps detailed/motion frames that score only 22-26 dB vs 360p.
3. Training crops: `python3 extract.py 1000 4 2 6` (ffmpeg clips -> 96 px LR / 576 px HR memmaps, ~10 min).
   `ffgrab.py`'s YUV->RGB (bt709, bilinear + full_chroma_int) is bit-exact (73-75 dB) with Chromium's decode.
4. Supervised: `python3 train.py train --name c32l6 --C 32 --L 6 --iters 15000`, then the 4K stage:
   `python3 train.py train --name c32l6f8 --C 32 --L 6 --F 8 --R 8 --init c32l6 --lr 5e-4 --iters 4000`.
5. Texture (GAN): `python3 train.py gan --name c32l6f8 --iters 1500 --wadv 0.05 --wgrad 0.05 --tag B`.
   Pick the checkpoint by eye (`train.py cmp --names a,b`), `gridmetric.py` (real 4K ~0.19) and `flicker.py`;
   ~500 iterations is best (later ones add speckle noise).
6. Ship: `python3 train.py export --name <ckpt>` writes `../extension/sr-models.js`;
   `python3 train.py ref --name <ckpt> --k 63391 [--fast]` writes the parity references for `dev/u4k/runtime-test.html`.

Shipped (`u4k_final2`): held-out 31.04 dB vs bicubic 30.91, sharpness 0.74, grid 0.24, no added flicker.
