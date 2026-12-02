"""Use a clean registered plate and local source appearance as video-inpainting constraints."""

from appearance import ar
from pathlib import Path
import sys
import cv2 as cv
import numpy as np


def luminance(im):
    return cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype(np.float32)


def edge_fit(a, b, size):
    def mean(v):
        return cv.boxFilter(v, -1, (size, size))

    am = mean(a)
    bm = mean(b)
    av = np.maximum(1, mean(a * a) - am * am)
    bv = np.maximum(1, mean(b * b) - bm * bm)
    cov = mean(a * b) - am * bm
    slope = cov / bv
    corr = cov / np.sqrt(av * bv)
    err = np.sqrt(np.maximum(0, av - cov * slope))
    return slope, am - slope * bm, corr, err, np.sqrt(bv)


def guide(frame, bg, clean, paper):
    gap = np.max(np.abs(frame.astype(np.int16) - bg.astype(np.int16)), axis=2)
    slope, bias, corr, err, std = edge_fit(luminance(frame), luminance(bg), 7)
    # A print edge seen with its polarity and contrast is a reliable background seed.
    matches = (
        (corr > 0.93)
        & (err < 9)
        & (std > 8)
        & (slope > 0.55)
        & (slope < 1.48)
        & (abs(bias) < 44)
    )
    occ = (gap > 20) & ~matches
    fg = cv.dilate(np.uint8(occ), np.ones((9, 9), np.uint8)) > 0
    unsure = paper & fg
    # Deep regions with a destroyed print edge and a coherent colored/dark tool
    # are known foreground. Retain source RGB even as the tool stops moving.
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    opaque = (cv.blur(np.float32(matches), (13, 13)) < 0.025) & (
        (gap > 58) | (hsv[:, :, 1] > 85)
    )
    opaque = cv.erode(np.uint8(opaque), np.ones((3, 3), np.uint8)) > 0
    known = paper & ~unsure
    out = frame.copy()
    out[known] = clean[known]
    mask = np.uint8(unsure & ~opaque) * 255
    return out, mask


def sample(folder, dest):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "surface_round3"))
    from run import still_refs
    import json

    meta = json.loads((folder / "meta.json").read_text())
    bg, clean, paper = still_refs(folder, meta)
    for k in ("source", "mask"):
        (dest / k).mkdir(parents=True, exist_ok=True)
    for i, path in enumerate(sorted((folder / "frames").glob("*.jpg"))):
        out, mask = guide(cv.imread(str(path)), bg, clean, paper)
        cv.imwrite(str(dest / "source" / f"{i:03}.png"), out)
        cv.imwrite(str(dest / "mask" / f"{i:03}.png"), mask)


if __name__ == "__main__":
    cv.setNumThreads(2)
    for path in sys.argv[2:]:
        f = Path(path)
        sample(f, Path(sys.argv[1]) / f.name)


def stabilize(raw, estimates, paper):
    """Only pool predictions when native RGB neighborhoods agree across time."""
    mid = len(raw) // 2
    original = raw[mid].astype(np.float32)
    target = estimates[mid].astype(np.float32)
    mass = np.ones(paper.shape, np.float32)
    total = target.copy()
    for i, (im, pred) in enumerate(zip(raw, estimates)):
        if i == mid:
            continue
        gap = np.max(abs(im.astype(np.float32) - original), axis=2)
        avg = cv.blur(np.minimum(gap, 45), (5, 5))
        agree = np.max(abs(pred.astype(np.float32) - target), axis=2)
        w = (
            np.clip(1 - gap / 12, 0, 1)
            * np.clip(1 - avg / 12, 0, 1)
            * np.clip(1 - agree / 66, 0, 1)
        )
        total += w[:, :, None] * pred
        mass += w
    fill = total / mass[:, :, None]
    # In opaque areas the model predicts what is already in the source. Snap
    # those pixels to the measured radiance rather than adding temporal noise.
    delta = np.max(abs(fill - original), axis=2)
    support = cv.blur(np.float32(delta < 17), (7, 7))
    snap = (
        (1 - np.clip((delta - 5) / 14, 0, 1))
        * np.clip((support - 0.35) / 0.45, 0, 1)
        * paper
    )
    fill += snap[:, :, None] * (original - fill)
    _, cable, _ = ar.chroma_cable(raw[mid])
    fill[cable] = original[cable]
    return np.uint8(np.clip(np.rint(fill), 0, 255))
