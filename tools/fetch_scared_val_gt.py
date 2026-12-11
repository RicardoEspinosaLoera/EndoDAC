"""Fetch the ground-truth depth of the SCARED validation frames without downloading the dataset.

The public copy of SCARED (huggingface.co/datasets/maxhallan7/scared) is one zip of 20-40 GB per
dataset. Only `dataset_N/keyframe_3/data/scene_points.tar.gz` of datasets 2-7 is needed, and of it
only the frames `predict --datasets scared-val` evaluates (every VAL_STRIDE-th line of
splits/endovis/val_files.txt). The zip is read through HTTP range requests and the inner tar.gz is
streamed, so nothing but the kept frames touches the disk.

Each kept frame is written under its original name as the left-view half of the original file
(rows 0-1023, three float32 channels), which is all the loaders use of it
(`cv2.imread(path, 3)[:, :, 0][0:1024, :]`), so `scared_depth` / `export_gt_depth.py` read it
unchanged. 16 MB instead of 31 MB. (A single-channel file would be smaller, but OpenCV cannot
read a one-channel float tiff with that flag.)

    python tools/fetch_scared_val_gt.py --out D:/scared_val_gt            # all six sequences
    python tools/fetch_scared_val_gt.py --out D:/scared_val_gt --list 2   # just list dataset_2.zip

Then copy <out>/datasetN/keyframe3/data/scene_points/ into the SCARED folder of the server.
"""
import argparse
import io
import os
import sys
import tarfile
import time
import zipfile

import cv2
import numpy as np
import requests

URL = "https://huggingface.co/datasets/maxhallan7/scared/resolve/main/dataset_{}.zip"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VAL_STRIDE = 5   # keep in step with cviu_revision.VAL_STRIDE


class HttpFile(io.RawIOBase):
    """Read-only seekable file over HTTP range requests, one cached block at a time."""

    def __init__(self, url, block=32 << 20):
        self.url, self.block, self.pos = url, block, 0
        self.s = requests.Session()
        self.s.headers["User-Agent"] = "generic-client"
        r = self.s.head(url, allow_redirects=True, timeout=60)
        r.raise_for_status()
        self.size = int(r.headers["Content-Length"])
        self.cache = {}          # block index -> bytes (the last few)
        self.fetched = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _block(self, i):
        if i not in self.cache:
            a, b = i * self.block, min((i + 1) * self.block, self.size) - 1
            for attempt in range(8):
                try:
                    r = self.s.get(self.url, headers={"Range": "bytes={}-{}".format(a, b)}, timeout=120)
                    r.raise_for_status()
                    if len(r.content) != b - a + 1:
                        raise IOError("short read")
                    break
                except Exception as e:   # network hiccup: wait and ask again
                    if attempt == 7:
                        raise
                    time.sleep(5 * (attempt + 1))
            self.fetched += len(r.content)
            if len(self.cache) >= 3:
                self.cache.pop(next(iter(self.cache)))
            self.cache[i] = r.content
        return self.cache[i]

    def readinto(self, buf):
        if self.pos >= self.size:
            return 0
        i, o = divmod(self.pos, self.block)
        chunk = self._block(i)[o:o + len(buf)]
        buf[:len(chunk)] = chunk
        self.pos += len(chunk)
        return len(chunk)


def reads_as(path, depth):
    """True if the loaders' read of `path` gives exactly `depth`."""
    back = cv2.imread(path, 3)
    if back is None or back.ndim != 3 or back.dtype != np.float32:
        return False
    back = back[:, :, 0][0:1024, :]
    return back.shape == depth.shape and bool(np.all((back == depth) | (np.isnan(back) & np.isnan(depth))))


def wanted_frames():
    """dataset number -> {scene_points index: file name} for the evaluated validation frames."""
    out = {}
    with open(os.path.join(ROOT, "splits", "endovis", "val_files.txt")) as f:
        lines = [l.split() for l in f.read().splitlines() if l.strip()][::VAL_STRIDE]
    for folder, frame, _ in lines:
        ds, kf = folder.split("/")
        assert kf == "keyframe3", folder
        out.setdefault(int(ds[7:]), {})[int(frame) - 1] = "scene_points{:06d}.tiff".format(int(frame) - 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", nargs="*", type=int)
    ap.add_argument("--list", type=int, help="print the keyframe_3 entries of this dataset's zip and stop")
    a = ap.parse_args()
    if a.list:
        z = zipfile.ZipFile(io.BufferedReader(HttpFile(URL.format(a.list)), 1 << 20))
        for i in z.infolist():
            if "keyframe_3" in i.filename:
                print("%10.1f MB  %s  %s" % (i.file_size / 1e6, "stored" if i.compress_type == 0 else "deflated", i.filename))
        return
    want = wanted_frames()
    for ds in a.datasets or sorted(want):
        need = dict(want[ds])
        dst = os.path.join(a.out, "dataset{}".format(ds), "keyframe3", "data", "scene_points")
        os.makedirs(dst, exist_ok=True)
        for k in [k for k, n in need.items() if os.path.exists(os.path.join(dst, n))]:
            need.pop(k)
        if not need:
            print("dataset{}: complete".format(ds), flush=True)
            continue
        h = HttpFile(URL.format(ds))
        z = zipfile.ZipFile(io.BufferedReader(h, 1 << 20))
        member = [i for i in z.infolist() if i.filename.replace("\\", "/").endswith("keyframe_3/data/scene_points.tar.gz")]
        if len(member) != 1:
            print("dataset{}: scene_points.tar.gz of keyframe_3 not found in the zip".format(ds), flush=True)
            continue
        print("dataset{}: {} frames to fetch from {} ({:.1f} GB)".format(
            ds, len(need), member[0].filename, member[0].file_size / 1e9), flush=True)
        names = {n: k for k, n in need.items()}
        t0 = time.time()
        with z.open(member[0]) as raw, tarfile.open(fileobj=raw, mode="r|gz") as tar:
            for ti in tar:
                base = os.path.basename(ti.name)
                if base not in names:
                    continue
                buf = np.frombuffer(tar.extractfile(ti).read(), np.uint8)
                img = cv2.imdecode(buf, 3)          # the flag the loaders pass to cv2.imread
                if img is None:
                    raise IOError("cannot decode " + ti.name)
                left = np.ascontiguousarray(img[0:1024]).astype(np.float32)   # left view, 3 channels
                depth = left[:, :, 0]
                path = os.path.join(dst, base)
                cv2.imwrite(path + ".tmp.tiff", left)
                if not reads_as(path + ".tmp.tiff", depth):
                    # an OpenCV that cannot write float tiffs (older builds save 8 bits): keep
                    # the file exactly as it is in the archive, 31 MB
                    with open(path + ".tmp.tiff", "wb") as f:
                        f.write(buf.tobytes())
                    if not reads_as(path + ".tmp.tiff", depth):
                        raise IOError("round trip changed the values of " + base)
                os.replace(path + ".tmp.tiff", path)
                names.pop(base)
                if len(names) % 10 == 0:
                    print("  dataset{}: {} left, {:.1f} GB read, {:.0f} s  (last {} shape {} valid {:.0f}%)".format(
                        ds, len(names), h.fetched / 1e9, time.time() - t0, base, img.shape,
                        100.0 * float((depth > 0).mean())), flush=True)
                if not names:
                    break
        print("dataset{}: done, {} missing, {:.1f} GB read in {:.0f} s".format(
            ds, len(names), h.fetched / 1e9, time.time() - t0), flush=True)
        if names:
            print("  not in the archive: " + ", ".join(sorted(names)[:10]), flush=True)


if __name__ == "__main__":
    sys.exit(main())
