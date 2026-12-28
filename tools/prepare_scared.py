"""Build the SCARED folder the loaders read from the original challenge archives.

Input: dataset_1.zip ... dataset_9.zip as released by the challenge (e.g. the copy at
huggingface.co/datasets/kairuo/scared). Output, for every keyframe the splits use:

    <out>/datasetN/keyframeM/data/<i>.jpg                         left view of video frame i-1
    <out>/datasetN/keyframeM/data/frame_data/frame_data%06d.json  all frames
    <out>/datasetN/keyframeM/data/scene_points/scene_points%06d.tiff
                                    the test frames and the evaluated validation frames only,
                                    stored exactly as in the archive

and <out>/train, <out>/test as links to <out>, the prefix export_gt_depth.py and the pose
loader put in front of the keyframe folder.

    python tools/prepare_scared.py --zips /data/zips --out /workspace/ENDOVIS

Datasets 8 and 9 number their keyframes from 0 in the archives and from 1 in the split files.
rgb.mp4 stacks the left view above the right one (2 x 1024 rows of 1280); frame i of the split
files is video frame i-1, as scene_points%06d.tiff is read with index i-1 by the loaders.
Keyframes already complete are skipped, so the command can be run again after an interruption.
"""
import argparse
import multiprocessing
import os
import sys
import tarfile
import tempfile
import time
import zipfile

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS = os.path.join(ROOT, "splits", "endovis")
VAL_STRIDE = 5   # keep in step with cviu_revision.VAL_STRIDE


def read_split(name):
    with open(os.path.join(SPLITS, name)) as f:
        return [l.split() for l in f.read().splitlines() if l.strip()]


def plan():
    """(dataset, keyframe) -> set of scene_points indices to keep (empty for training keyframes)."""
    todo = {}
    for name in ("train_files.txt", "val_files.txt", "test_files.txt"):
        for folder, _, _ in read_split(name):
            ds, kf = folder.split("/")
            todo.setdefault((int(ds[7:]), int(kf[8:])), set())
    for folder, frame, _ in read_split("test_files.txt") + read_split("val_files.txt")[::VAL_STRIDE]:
        ds, kf = folder.split("/")
        todo[(int(ds[7:]), int(kf[8:]))].add(int(frame) - 1)
    return todo


def member(z, ds, kf, tail):
    # datasets 8 and 9 (the challenge's test release) number their keyframes from 0, the split
    # files from 1: datasetN/keyframeK of the splits is keyframe_{K-1} of those two archives
    zkf = kf - 1 if ds in (8, 9) else kf
    hits = [i for i in z.infolist()
            if i.filename.replace("\\", "/").endswith("dataset_{}/keyframe_{}/data/{}".format(ds, zkf, tail))]
    if len(hits) != 1:
        raise IOError("dataset_{}.zip: {} entries end in keyframe_{}/data/{}".format(ds, len(hits), zkf, tail))
    return hits[0]


def do_keyframe(job):
    zips, out, ds, kf, depth_idx, quality = job
    tag = "dataset{}/keyframe{}".format(ds, kf)
    dst = os.path.join(out, "dataset{}".format(ds), "keyframe{}".format(kf), "data")
    done = os.path.join(dst, "prepared.txt")
    if os.path.exists(done):
        return tag + ": already prepared"
    t0 = time.time()
    os.makedirs(os.path.join(dst, "frame_data"), exist_ok=True)
    z = zipfile.ZipFile(os.path.join(zips, "dataset_{}.zip".format(ds)))

    # frames: the video is copied out of the zip because OpenCV needs a seekable file
    with tempfile.NamedTemporaryFile(suffix=".mp4", dir=dst, delete=False) as tmp:
        with z.open(member(z, ds, kf, "rgb.mp4")) as src:
            while True:
                chunk = src.read(1 << 24)
                if not chunk:
                    break
                tmp.write(chunk)
    cap = cv2.VideoCapture(tmp.name)
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame.shape[:2] != (2048, 1280):
            raise IOError("{}: video frame of shape {}, expected 2048 x 1280".format(tag, frame.shape))
        n += 1
        if not cv2.imwrite(os.path.join(dst, "{}.jpg".format(n)), frame[0:1024],
                           [cv2.IMWRITE_JPEG_QUALITY, quality]):
            raise IOError("{}: cannot write frame {}".format(tag, n))
    cap.release()
    os.remove(tmp.name)
    if n == 0:
        raise IOError("{}: no frame decoded from rgb.mp4".format(tag))

    n_json = 0
    with z.open(member(z, ds, kf, "frame_data.tar.gz")) as raw, tarfile.open(fileobj=raw, mode="r|gz") as tar:
        for ti in tar:
            base = os.path.basename(ti.name)
            if ti.isfile() and base.endswith(".json"):
                with open(os.path.join(dst, "frame_data", base), "wb") as f:
                    f.write(tar.extractfile(ti).read())
                n_json += 1

    names = {"scene_points{:06d}.tiff".format(i) for i in depth_idx}
    if names:
        os.makedirs(os.path.join(dst, "scene_points"), exist_ok=True)
        with z.open(member(z, ds, kf, "scene_points.tar.gz")) as raw, tarfile.open(fileobj=raw, mode="r|gz") as tar:
            for ti in tar:
                base = os.path.basename(ti.name)
                if base in names:
                    with open(os.path.join(dst, "scene_points", base), "wb") as f:
                        f.write(tar.extractfile(ti).read())
                    names.discard(base)
                    if not names:
                        break
        if names:
            raise IOError("{}: {} scene_points not in the archive, e.g. {}".format(tag, len(names), sorted(names)[:3]))

    with open(done, "w") as f:
        f.write("frames {}\nframe_data {}\nscene_points {}\njpeg_quality {}\n".format(n, n_json, len(depth_idx), quality))
    return "{}: {} frames, {} frame_data, {} scene_points, {:.0f} s".format(tag, n, n_json, len(depth_idx), time.time() - t0)


def run(job):
    try:
        return do_keyframe(job)
    except Exception as e:   # one bad keyframe must not hide the state of the others
        return "FAILED dataset{}/keyframe{}: {!r}".format(job[2], job[3], e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", required=True, help="folder holding dataset_1.zip ... dataset_9.zip")
    ap.add_argument("--out", required=True, help="the SCARED folder of cviu_config.yaml (data.scared)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--jpeg_quality", type=int, default=95)
    a = ap.parse_args()
    todo = plan()
    jobs = [(a.zips, a.out, ds, kf, sorted(idx), a.jpeg_quality) for (ds, kf), idx in sorted(todo.items())]
    print("{} keyframes, {} scene_points files".format(len(jobs), sum(len(j[4]) for j in jobs)), flush=True)
    os.makedirs(a.out, exist_ok=True)
    failed = 0
    with multiprocessing.Pool(a.workers) as pool:
        # the keyframes with ground truth read tens of GB of tar.gz: start them first
        for msg in pool.imap_unordered(run, sorted(jobs, key=lambda j: -len(j[4]))):
            failed += msg.startswith("FAILED")
            print(msg, flush=True)
    for link in ("train", "test"):
        p = os.path.join(a.out, link)
        if not os.path.lexists(p):
            os.symlink(".", p)

    # every frame a split names, and its two neighbours, must now be on disk
    missing = 0
    for name in ("train_files.txt", "val_files.txt", "test_files.txt"):
        for folder, frame, _ in read_split(name):
            for i in (int(frame) - 1, int(frame), int(frame) + 1):
                if not os.path.exists(os.path.join(a.out, folder, "data", "{}.jpg".format(i))):
                    missing += 1
                    if missing <= 5:
                        print("missing {}/data/{}.jpg ({})".format(folder, i, name))
    print("check: {} missing frame(s), {} failed keyframe(s)".format(missing, failed), flush=True)
    return 1 if (missing or failed) else 0


if __name__ == "__main__":
    sys.exit(main())
