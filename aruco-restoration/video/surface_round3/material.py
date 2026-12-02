"""Remove mixed paper-edge pixels with two-sided surface samples and stabilize view changes."""

import cv2 as cv
import numpy as np
from discover import ar, pl
from refine import poses, rectified


def seam(image, repaired, mask, green):
    region = np.uint8(mask > 25)
    if not region.any():
        return repaired.copy(), 0
    y, x = np.where(region)
    t, b = max(0, int(y.min()) - 15), min(region.shape[0], int(y.max()) + 16)
    l, r = max(0, int(x.min()) - 15), min(region.shape[1], int(x.max()) + 16)
    roi = np.s_[t:b, l:r]
    region = region[roi]
    c = repaired[roi].astype(np.float32)
    ink = image[roi]
    yy, xx = np.indices(region.shape, dtype=np.float32)
    d = cv.distanceTransform(region, cv.DIST_L2, 5) - cv.distanceTransform(
        1 - region, cv.DIST_L2, 5
    )
    smooth = cv.GaussianBlur(d, (0, 0), 1.35)
    gx = cv.Sobel(smooth, cv.CV_32F, 1, 0)
    gy = cv.Sobel(smooth, cv.CV_32F, 0, 1)
    norm = np.maximum(np.hypot(gx, gy), 0.01)
    nx = gx / norm
    ny = gy / norm
    # Stop at the first intact, mutually consistent material on BOTH sides.
    a = cv.remap(
        c,
        xx + (6 - d) * nx,
        yy + (6 - d) * ny,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    z = cv.remap(
        c,
        xx - (6 + d) * nx,
        yy - (6 + d) * ny,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    mix = np.clip((d + 6) / 12, 0, 1)[:, :, None]
    target = mix * a + (1 - mix) * z
    signal = c - target
    good = (abs(d) < 5.6) & (np.max(abs(a - z), axis=2) < (56 if green else 23))
    if green:
        good &= ar.material_pixels(np.uint8(a), "green") & ar.material_pixels(
            np.uint8(z), "green"
        )
    else:
        good &= np.max(np.abs(ink.astype(np.float32) - c), axis=2) > 7
    _, cable, _ = ar.chroma_cable(ink)
    good &= ~cable
    weight = (
        good
        * np.clip(1 - (abs(d) / 6) ** 3, 0, 1)
        * np.clip((np.mean(signal, axis=2) - (1.3 if green else 2)) / 7, 0, 1)
    )
    output = repaired.copy()
    output[roi] = np.uint8(np.clip(np.rint(c - weight[:, :, None] * signal), 0, 255))
    return output, int((weight > 0.45).sum())


def clear_seam_reference(raw, repaired, mask, q):
    color = rectified(repaired, q).astype(np.float32)
    src = rectified(raw, q).astype(np.float32)
    hole = rectified(np.uint8(mask > 225) * 255, q) > 230
    known = rectified(np.full(mask.shape, 255, np.uint8), q) > 250
    if hole.sum() < 80:
        return np.zeros_like(color)
    inside = cv.distanceTransform(np.uint8(hole), cv.DIST_L2, 5)
    outside = cv.distanceTransform(np.uint8(~hole), cv.DIST_L2, 5)
    a = (inside > 3) & (inside < 16)
    b = (outside > 4) & (outside < 18) & known
    if not a.any() or not b.any():
        return np.zeros_like(color)
    center = np.median(color[a], axis=0)
    b &= np.max(np.abs(src - center), axis=2) < 32

    def side(im, region, sigma):
        w = cv.GaussianBlur(np.float32(region), (0, 0), sigma)
        total = cv.GaussianBlur(im * np.float32(region)[:, :, None], (0, 0), sigma)
        return total / np.maximum(w[:, :, None], 0.001), w

    outer, n = side(src, b, 8)
    inner, m = side(color, a, 8)
    edge = (inside > 0) & (inside < 5) & (n > 0.055) & (m > 0.07)
    delta, weight = side(np.clip(outer - inner, -16, 16), edge, 13)
    return np.float32(
        delta
        * np.clip(weight / 0.035, 0, 1)[:, :, None]
        * np.exp(-inside / 24)[:, :, None]
    )


def finish(frames, base, masks, folder, meta):
    green = meta["target"] == "green"
    obj = meta["targets"][0]
    _, qs = poses(frames, meta, obj, folder / obj["name"])
    seed = obj["seed"]
    tone = (
        None
        if green
        else clear_seam_reference(
            frames[seed], base[seed], masks[seed], np.float32(obj["q"])
        )
    )
    corrected = []
    stats = []
    for raw, im, m, q in zip(frames, base, masks, qs):
        if tone is not None and q is not None:
            delta = pl.project_texture(tone, q, im.shape[1::-1])
            weight = m.astype(np.float32) / 255
            im = np.uint8(
                np.clip(np.rint(im + delta * weight[:, :, None] * 0.82), 0, 255)
            )
        im, count = seam(raw, im, m, green)
        if green and (m > 230).any():
            # Compare small dark blemishes with those on adjacent real green plastic.
            lum = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
            kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
            dark = cv.morphologyEx(lum, cv.MORPH_BLACKHAT, kernel).astype(np.float32)
            collar = (
                (cv.dilate(np.uint8(m > 25), np.ones((19, 19), np.uint8)) > 0)
                & (m == 0)
                & ar.material_pixels(raw, "green")
            )
            if collar.sum() > 30:
                threshold = max(3, np.percentile(dark[collar], 92))
                core = cv.erode(np.uint8(m > 230), np.ones((5, 5), np.uint8)) > 0
                extra = np.clip(dark - threshold, 0, 11) * core * 0.76
                im = np.uint8(np.clip(im + extra[:, :, None], 0, 255))
        corrected.append(im)
        stats.append({"seam_pixels": count})
    results = []
    for i, (im, raw, q, mask) in enumerate(zip(corrected, frames, qs, masks)):
        result = im.copy()
        core = cv.erode(np.uint8(mask > 235), np.ones((5, 5), np.uint8)) > 0
        if not core.any() or q is None:
            results.append(result)
            continue
        y, x = np.where(core)
        l, r = x.min(), x.max() + 1
        t, b = y.min(), y.max() + 1
        box = np.s_[t:b, l:r]
        size = (int(r - l), int(b - t))
        dst = np.float64([[1, 0, -l], [0, 1, -t], [0, 0, 1]]) @ ar.marker_matrix(q)
        cur = im[box].astype(np.float32)
        obs = raw[box].astype(np.float32)
        total = cur.copy()
        mass = np.ones(cur.shape[:2], np.float32)
        for step in (-10, -6, -3, -1, 1, 3, 6, 10):
            j = i + step
            if not 0 <= j < len(qs) or qs[j] is None:
                continue
            h = dst @ np.linalg.inv(ar.marker_matrix(qs[j]))

            def warp(a):
                return cv.warpPerspective(a, h, size)

            valid = warp(masks[j]) > 240
            diff = np.mean(abs(warp(frames[j]).astype(np.float32) - obs), axis=2)
            neighbor = warp(corrected[j]).astype(np.float32)
            disagreement = np.mean(abs(neighbor - cur), axis=2)
            w = (
                valid
                * np.clip(1 - diff / 30, 0, 1)
                * np.clip(1 - disagreement / 25, 0, 1)
            )
            total += w[:, :, None] * neighbor
            mass += w
        target = total / mass[:, :, None]
        # Retain spatial texture from the current frame, only stabilize the illumination band.
        shift = (
            cv.GaussianBlur((target - cur).astype(np.float32), (0, 0), 1.1)
            if not green
            else target - cur
        )
        out = np.uint8(np.clip(np.rint(cur + shift * 0.85), 0, 255))
        result[box][core[box]] = out[core[box]]
        results.append(result)
    return results, stats
