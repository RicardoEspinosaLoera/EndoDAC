"""Store SCARED frames already resized to the network input, for a faster data loader.

For every frame the split files can load (each listed frame and its two neighbours) this
writes <data>/<folder>/data/<W>x<H>/<i>.png: the frame after the loader's own resize[0]
(Lanczos, as in MonoDataset), without loss. SCAREDDataset.get_color reads that file when it
exists. `--verify N` then builds N training items with and without the copies, under the same
random state, and reports the largest difference between the tensors.

    python tools/cache_scared_resized.py --data_path /workspace/ENDOVIS --verify 200
"""
import argparse
import multiprocessing
import os
import random
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from datasets.scared_dataset import SCAREDRAWDataset  # noqa: E402
from utils.utils import readlines  # noqa: E402

SPLITS = os.path.join(ROOT, "splits", "endovis")
A = None
DS = None


def lines(name):
    return readlines(os.path.join(SPLITS, name))


def dataset(names, is_train):
    return SCAREDRAWDataset(A.data_path, names, A.height, A.width, [0, -1, 1], 4,
                            is_train=is_train, img_ext=".jpg")


def init(a):
    global A, DS
    A = a
    DS = dataset(lines("train_files.txt"), False)


def one(job):
    folder, i = job
    src = DS.get_image_path(folder, i, "l")
    dst_dir = os.path.join(os.path.dirname(src), "{}x{}".format(A.width, A.height))
    dst = os.path.join(dst_dir, "{}.png".format(i))
    if os.path.exists(dst):
        return 0
    if not os.path.exists(src):
        return -1
    os.makedirs(dst_dir, exist_ok=True)
    DS.resize[0](DS.loader(src)).save(dst + ".tmp", format="PNG")
    os.replace(dst + ".tmp", dst)
    return 1


def item(ds, k, seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    return ds[k]


def verify(n):
    names = lines("train_files.txt")
    ds = dataset(names, True)
    ds.consistent_color_aug = True
    worst, flips = 0.0, 0
    rng = random.Random(0)
    picks = [rng.randrange(len(names)) for _ in range(n)]
    real_exists = os.path.exists
    for seed, k in enumerate(picks):
        new = item(ds, k, seed)
        os.path.exists = lambda p: False if p.endswith(".png") else real_exists(p)   # hide the copies
        try:
            old = item(ds, k, seed)
        finally:
            os.path.exists = real_exists
        assert set(new) == set(old)
        d = max(float((new[key].float() - old[key].float()).abs().max()) for key in new)
        worst = max(worst, d)
        flips += d > 0
    print("verify: {} items, {} differ, largest difference {:.6f} (in [0, 1] units; 1/255 = {:.6f})".format(
        n, flips, worst, 1 / 255.0))
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--verify", type=int, default=0)
    a = ap.parse_args()
    init(a)
    jobs = set()
    for name in ("train_files.txt", "val_files.txt", "test_files.txt"):
        for line in lines(name):
            folder, frame = line.split()[:2]
            jobs.update((folder, int(frame) + d) for d in (-1, 0, 1))
    with multiprocessing.Pool(a.workers, initializer=init, initargs=(a,)) as pool:
        res = pool.map(one, sorted(jobs), chunksize=64)
    print("{} frames: {} written, {} already there, {} without a source frame".format(
        len(jobs), res.count(1), res.count(0), res.count(-1)), flush=True)
    if a.verify:
        verify(a.verify)
    return 1 if res.count(-1) else 0


if __name__ == "__main__":
    sys.exit(main())
