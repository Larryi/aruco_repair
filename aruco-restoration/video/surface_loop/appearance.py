"""Build one view-registered material sample from original pixels around a printed face."""

import sys
from pathlib import Path
import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt, median_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "surface_round2"))
from discover import ar, pl, rg
from refine import rectified


def harmonic(values, known):
    # Solve the smooth extension at multiple resolutions. Known samples retain
    # their measured value; a missing corner cannot inject a zero-color stripe.
    last = None
    for scale, iters in ((12, 100), (6, 80), (3, 50), (1, 35)):
        size = tuple(max(1, s // scale) for s in known.shape[::-1])
        w = cv.resize(np.float32(known), size, interpolation=cv.INTER_AREA)
        c = cv.resize(
            values.astype(np.float32) * np.float32(known)[:, :, None],
            size,
            interpolation=cv.INTER_AREA,
        ) / np.maximum(w[:, :, None], 1e-5)
        if last is None:
            ij = distance_transform_edt(
                w < 0.05, return_distances=False, return_indices=True
            )
            v = c[tuple(ij)]
        else:
            v = cv.resize(last, size, interpolation=cv.INTER_LINEAR)
        for _ in range(iters):
            avg = cv.blur(v, (3, 3))
            v = avg + (c - avg) * w[:, :, None]
        last = v
    return last


def canonical(image, q, paper, neighbors, green):
    src = rectified(image, q).astype(np.float32)
    valid = rectified(np.ones(image.shape[:2], np.uint8) * 255, q) > 250
    hom = pl.UV @ np.linalg.inv(ar.marker_matrix(q))
    uv_poly = rg.project(hom, paper)
    block = rg.outline(valid.shape, [uv_poly]) > 0
    avoid = (
        rg.outline(
            valid.shape,
            [rg.project(hom, ar.extent_polygon(n, [0.21] * 4)) for n in neighbors],
        )
        > 0
        if neighbors
        else np.zeros_like(block)
    )
    safe = valid & ~(
        cv.dilate(np.uint8(block | avoid), np.ones((11, 11), np.uint8)) > 0
    )
    distance = cv.distanceTransform(np.uint8(~block), cv.DIST_L2, 5)
    if green:
        spec = ar.material_pixels(np.uint8(src), "green")
        safe &= (
            cv.morphologyEx(np.uint8(spec), cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            > 0
        )
    ring = safe & (distance < 20)
    if ring.sum() < 24:
        ring = safe & (distance < 55)
    if ring.sum() < 24:
        raise ValueError("Insufficient visible material")
    color = np.median(src[ring], axis=0)
    if not green:
        # Remove neighboring plastic rims, the pipette and strong table lines
        # from the material field, even if they touch the exterior paper border.
        safe &= (np.max(abs(src - color), axis=2) < 32) & (distance < 78)
    if green:
        base = np.float32(pl.green_texture(image, q)[0])
        # The periodic template supplies the holes. Extend measured shading
        # differences smoothly across the occluded span.
        diff = src - base
        good = safe & (np.max(abs(diff), axis=2) < 40) & (distance < 65)
        base += harmonic(np.clip(diff, -18, 18), good) if good.sum() > 40 else 0
    else:
        base = harmonic(src, safe)
        # Sample non-repeating fine texture from the surrounding visible
        # material, weighted by its distance and local surface agreement.
        detail = src - cv.GaussianBlur(src, (0, 0), 1.65)
        clean = cv.erode(np.uint8(safe), np.ones((7, 7), np.uint8)) > 0
        limit = (
            np.clip(np.percentile(np.abs(detail[clean]), 85), 1.1, 6)
            if clean.any()
            else 1.0
        )
        num = np.zeros_like(base)
        mass = np.zeros_like(valid, np.float32)
        yy, xx = np.indices(valid.shape)
        for dy, dx in (
            (0, 128),
            (0, -128),
            (115, 28),
            (-115, -28),
            (94, -83),
            (-94, 83),
            (35, 85),
            (-35, -85),
            (76, 0),
            (-76, 0),
        ):
            y = (yy + dy).clip(0, valid.shape[0] - 1)
            x = (xx + dx).clip(0, valid.shape[1] - 1)
            good = clean[y, x] & ((yy + dy) == y) & ((xx + dx) == x)
            weight = good * np.clip(
                1 - np.max(abs(src[y, x] - base), axis=2) / 32, 0, 1
            )
            num += np.clip(detail[y, x], -2 * limit, 2 * limit) * weight[:, :, None]
            mass += weight
        base += num / np.maximum(1, mass[:, :, None])
    return np.uint8(np.clip(base, 0, 255)), block, safe


def apply(frames, base, masks, qs, seed, q, paper, neighbors, green, learned=None):
    ref, hole, safe = canonical(frames[seed], q, paper, neighbors, green)
    if learned is not None:
        ref = learned
    zone = (cv.dilate(np.uint8(hole), np.ones((33, 33), np.uint8)) > 0) & ~hole & safe
    shifts = []
    for im, pose in zip(frames, qs):
        if pose is None:
            shifts.append(np.full(3, np.nan))
            continue
        a = rectified(im, pose)
        diff = a.astype(np.float32) - ref
        ok = zone & (np.max(np.abs(diff), axis=2) < 35)
        shifts.append(
            np.median(diff[ok], axis=0) if ok.sum() > 50 else np.full(3, np.nan)
        )
    shifts = np.array(shifts)
    for k in range(3):
        v = shifts[:, k]
        idx = np.flatnonzero(np.isfinite(v))
        shifts[:, k] = np.interp(np.arange(len(v)), idx, v[idx]) if len(idx) else 0
    shifts = median_filter(shifts, size=(5, 1), mode="nearest").clip(-23, 23)
    results = []
    for i, (im, old, mask, pose) in enumerate(zip(frames, base, masks, qs)):
        if pose is None or not mask.any():
            results.append(old)
            continue
        y, x = np.where(mask > 0)
        l, r = max(0, x.min() - 8), min(im.shape[1], x.max() + 9)
        t, b = max(0, y.min() - 8), min(im.shape[0], y.max() + 9)
        roi = np.s_[t:b, l:r]
        size = (int(r - l), int(b - t))
        H = ar.marker_matrix(pose - np.float32([l, t])) @ np.linalg.inv(pl.UV)
        fill = cv.warpPerspective(ref, H, size).astype(np.float32)
        if i and qs[i - 1] is not None:
            velocity = np.median(pose - qs[i - 1], axis=0)
            spread = np.linalg.norm(velocity)
            if spread > 1:
                dx, dy = velocity * min(0.36, 4.5 / spread)
                a = cv.warpAffine(
                    fill,
                    np.float32([[1, 0, dx], [0, 1, dy]]),
                    size,
                    borderMode=cv.BORDER_REPLICATE,
                )
                b2 = cv.warpAffine(
                    fill,
                    np.float32([[1, 0, -dx], [0, 1, -dy]]),
                    size,
                    borderMode=cv.BORDER_REPLICATE,
                )
                fill = (a + b2 + 2 * fill) * 0.25
        fill += shifts[i]
        hard = np.uint8(mask[roi] > 32)
        # Soft seam is allowed only where the material is actually observed on
        # both sides. The source image supplies the foreground at all other edges.
        dist = cv.distanceTransform(hard, cv.DIST_L2, 5)
        w = np.clip((dist + 0.2) / 2.5, 0, 1) * np.float32(mask[roi]) / 255
        if green:
            w *= 0.34
        _, cable, _ = ar.chroma_cable(im[roi])
        w[cable] = 0
        out = old.copy()
        out[roi] = np.uint8(
            np.clip(np.rint(old[roi] + (fill - old[roi]) * w[:, :, None]), 0, 255)
        )
        results.append(out)
    return results
