"""Seed a moving occluder from a temporally estimated printed background."""

import argparse
import json
from pathlib import Path

import av
import cv2 as cv
import numpy as np
from discover import ar, rg


def plate(source, bounds):
    l, t, r, b = bounds
    with av.open(str(source)) as cap:
        stream = cap.streams.video[0]
        pts = sorted(p.pts for p in cap.demux(stream) if p.pts is not None)
        samples = []
        for i in np.linspace(0, len(pts) - 1, 35, dtype=int):
            cap.seek(pts[i], stream=stream)
            f = next(x for x in cap.decode(stream) if x.pts == pts[i])
            samples.append(f.to_ndarray(format="bgr24")[t:b, l:r])
    return np.uint8(np.median(samples, axis=0))


def motion(im, bg):
    a = cv.GaussianBlur(im, (3, 3), 0.7).astype(np.int16)
    b = cv.GaussianBlur(bg, (3, 3), 0.7).astype(np.int16)
    offsets = np.median((a - b).reshape(-1, 3), axis=0).clip(-14, 14)
    a = a - offsets
    dif = np.minimum.reduce(
        [
            np.max(np.abs(a - np.roll(b, (y, x), (0, 1))), axis=2)
            for y in (-1, 0, 1)
            for x in (-1, 0, 1)
        ]
    )
    mask = cv.morphologyEx(
        np.uint8(dif > 23),
        cv.MORPH_CLOSE,
        cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11)),
    )
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, ar.K3)
    labels, idx, stats, _ = cv.connectedComponentsWithStats(mask)
    keep = np.array(
        [False] + [stats[j, cv.CC_STAT_AREA] > 160 for j in range(1, labels)]
    )
    return np.uint8(keep[idx]) * 255


def prepare(source, work):
    meta = json.loads((work / "meta.json").read_text())
    bg = plate(source, meta["bounds"])
    cv.imwrite(str(work / "printed-background.png"), bg)
    imgs = sorted((work / "frames").glob("*.jpg"))
    paper = (
        rg.outline(bg.shape[:2], [np.float32(t["paper"]) for t in meta["targets"]]) > 0
    )
    candidates = []
    for i, p in enumerate(imgs):
        mask = motion(cv.imread(str(p)), bg)
        fraction = (mask[paper] > 0).mean()
        area = np.mean(mask > 0)
        if 0.05 < fraction < 0.95 and area > 0.035:
            candidates.append(
                (min(fraction, 1 - fraction) * min(1, area / 0.16), i, mask)
            )
    if not candidates:
        return None
    _, i, mask = max(candidates, key=lambda e: e[0])
    cv.imwrite(str(work / "tool-seed.png"), mask)
    return {
        "frames": str(work / "frames"),
        "seed": i,
        "mask": str(work / "tool-seed.png"),
        "output": str(work / "foreground"),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("work", type=Path)
    args = p.parse_args()
    spec = prepare(args.source, args.work)
    (args.work / "foreground-job.json").write_text(json.dumps([spec] if spec else []))
    print(spec)
