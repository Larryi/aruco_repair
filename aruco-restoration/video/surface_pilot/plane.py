"""Estimate a surface pose from visible tracks; paint one stable texture in that plane."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import auto_repair as ar
import repair_group as rg

SIZE = 384
UV = np.float64([[96, 0, 144], [0, 96, 144], [0, 0, 1]])


def seed_points(image, quad, material):
    support = rg.outline(image.shape[:2], [ar.extent_polygon(quad, [0.40] * 4)])
    paper = rg.outline(image.shape[:2], [quad])
    if material == "green":
        support &= np.uint8(ar.material_pixels(image, "green") | (paper > 0)) * 255
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    corners = cv.goodFeaturesToTrack(gray, 90, 0.006, 3, mask=support)
    # Place extra queries on visible printed features and the surrounding plane.
    yy, xx = np.where(support[::9, ::9] > 0)
    grid = np.column_stack((xx * 9, yy * 9)).astype(np.float32)
    if corners is None:
        return grid
    return np.vstack((corners.reshape(-1, 2), grid))


def relative_poses(points, tracks, visible, seed, quad, shape):
    poses = []
    for coords, valid in zip(tracks, visible, strict=True):
        valid = valid.astype(bool) & np.isfinite(coords).all(axis=1)
        if valid.sum() < 6:
            poses.append(None)
            continue
        h, inliers = cv.findHomography(points[valid], coords[valid], cv.RANSAC, 2.1)
        if h is None or inliers.sum() < 6:
            poses.append(None)
            continue
        q = rg.project(h, quad)
        area = abs(cv.contourArea(q)) / max(1, abs(cv.contourArea(quad)))
        if not cv.isContourConvex(q) or not 0.15 < area < 8:
            poses.append(None)
            continue
        poses.append(h)
    poses[seed] = np.eye(3)
    return poses


def green_texture(image, quad):
    to_uv = UV @ np.linalg.inv(ar.marker_matrix(quad))
    rect = cv.warpPerspective(image, to_uv, (SIZE, SIZE)).astype(np.float32)
    green = ar.material_pixels(rect.astype(np.uint8), "green")
    # A translation joining neighboring wells repeats their rims and shadows.
    # Estimate it on exposed material, in the plane of this particular tray.
    band = np.zeros_like(green)
    band[100:280, 10:290] = True
    valid = (cv.erode(np.uint8(green), np.ones((11, 11), np.uint8)) > 0) & band
    hp = cv.Sobel(cv.cvtColor(rect, cv.COLOR_BGR2GRAY), cv.CV_32F, 1, 0)
    candidates = []
    for dx in range(15, 75):
        for dy in range(-8, 9):
            shifted = np.roll(hp, (dy, dx), axis=(0, 1))
            use = valid & np.roll(valid, (dy, dx), axis=(0, 1))
            if use.sum() < 220:
                continue
            a, b = hp[use], shifted[use]
            similarity = (a * b).sum() / max(1.0, np.linalg.norm(a) * np.linalg.norm(b))
            candidates.append((similarity - 0.0007 * dx, dx, dy))
    if not candidates:
        raise ValueError("Too little exposed green material for a period estimate")
    _, dx, dy = max(candidates)
    # Perspective can compress the apparent hole spacing across a clipped
    # sticker. Fit the mapping to the next well using exposed surface gradients.
    from scipy.optimize import minimize

    y, x = np.nonzero(valid)
    x, y = x[::3].astype(np.float32), y[::3].astype(np.float32)

    def transform(params):
        step_x, step_y, scale_x, scale_y, shear_x, shear_y = params
        return np.float32(
            [
                [1 + scale_x, shear_x, step_x - scale_x * 128 - shear_x * 160],
                [shear_y, 1 + scale_y, step_y - scale_y * 160 - shear_y * 128],
                [0, 0, 1],
            ]
        )

    def cost(params):
        mat = transform(params)
        xx = (mat[0, 0] * x + mat[0, 1] * y + mat[0, 2])[:, None]
        yy = (mat[1, 0] * x + mat[1, 1] * y + mat[1, 2])[:, None]
        ok = cv.remap(valid.astype(np.uint8), xx, yy, cv.INTER_NEAREST).ravel() > 0
        if ok.sum() < 80:
            return 1.0
        a = hp[y[ok].astype(int), x[ok].astype(int)]
        b = cv.remap(hp, xx, yy, cv.INTER_LINEAR).ravel()[ok]
        return 1 - float(
            (a * b).sum() / max(1.0, np.linalg.norm(a) * np.linalg.norm(b))
        )

    directions = np.diag([2.0, 1.0, 0.03, 0.02, 0.02, 0.02])
    solutions = []
    for pitch in (dx, 0.82 * dx, 0.68 * dx, 1.10 * dx):
        par = [pitch, dy, 0.0, 0.0, 0.0, 0.0]
        res = minimize(
            cost,
            par,
            method="Powell",
            bounds=[
                (max(12, pitch - 6), pitch + 6),
                (-9, 9),
                (-0.2, 0.1),
                (-0.16, 0.12),
                (-0.10, 0.10),
                (-0.10, 0.10),
            ],
            options={"maxiter": 8, "xtol": 0.003, "direc": directions.copy()},
        )
        solutions.append((cost(res.x), res.x))
    _, params = min(solutions, key=lambda item: item[0])
    periodic = transform(params)
    accum = np.zeros_like(rect)
    mass = np.zeros(rect.shape[:2], np.float32)
    safe = cv.erode(np.uint8(green), np.ones((5, 5), np.uint8)).astype(np.float32)
    for step in range(-12, 13):
        shift = np.linalg.matrix_power(periodic, step)[:2]
        weight = cv.warpAffine(safe, shift, (SIZE, SIZE)) / (1 + abs(step)) ** 1.4
        accum += cv.warpAffine(rect, shift, (SIZE, SIZE)) * weight[:, :, None]
        mass += weight
    texture = np.uint8(np.clip(accum / np.maximum(mass[:, :, None], 1e-6), 0, 255))
    missing = mass < 0.01
    if missing.all():
        raise ValueError("No valid material donor")
    # Nearest observed row supplies only texels with no same-row donor.
    from scipy.ndimage import distance_transform_edt

    indices = distance_transform_edt(
        missing, return_distances=False, return_indices=True
    )
    texture[missing] = texture[indices[0][missing], indices[1][missing]]
    return texture, params.round(4).tolist()


def footprint(image, paper, quad, mid, tool, static=False):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    region = rg.outline(gray.shape, [ar.extent_polygon(quad, [0.27] * 4)]) > 0
    visible = region & paper
    if tool is not None:
        visible &= ~tool
    if visible.sum() < 9:
        return np.zeros_like(gray)
    mask = ~visible
    score, _evidence = ar.code_evidence(gray, quad, mid, mask)
    if score < 0.7:
        # A tiny exposed wedge can be too small to decode. Allow it only
        # if its pixels resemble both ink and paper in expected positions.
        binary = np.where(ar.BITS[mid].reshape(6, 6), 255, 0).astype(np.uint8)
        binary = cv.copyMakeBorder(binary, 1, 1, 1, 1, cv.BORDER_CONSTANT, value=255)
        ut = np.float64([[6, 0, 0.5], [0, 6, 0.5], [0, 0, 1]])
        templ = cv.warpPerspective(
            binary,
            ar.marker_matrix(quad) @ np.linalg.inv(ut),
            gray.shape[::-1],
            flags=cv.INTER_NEAREST,
            borderValue=255,
        )
        black, white = gray[visible & (templ < 1)], gray[visible & (templ > 254)]
        if min(len(black), len(white)) < 5 or np.median(white) - np.median(black) < 48:
            return np.zeros_like(gray)
    return np.uint8(visible) * 255


def project_texture(texture, quad, size):
    return cv.warpPerspective(
        texture,
        ar.marker_matrix(quad) @ np.linalg.inv(UV),
        size,
        borderMode=cv.BORDER_REPLICATE,
    )


def flow_poses(images, seed, quad, material):
    gray = [cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in images]
    poses = [None] * len(gray)
    poses[seed] = np.eye(3)
    pts = seed_points(images[seed], quad, material)
    for step in (-1, 1):
        active = np.ones(len(pts), bool)
        prev = pts.reshape(-1, 1, 2)
        for i in range(seed + step, -1 if step < 0 else len(gray), step):
            args = {"winSize": (21, 21), "maxLevel": 3}
            now, ok, _ = cv.calcOpticalFlowPyrLK(
                gray[i - step], gray[i], prev, None, **args
            )
            back, ok2, _ = cv.calcOpticalFlowPyrLK(
                gray[i], gray[i - step], now, None, **args
            )
            active &= (
                (ok.ravel() > 0)
                & (ok2.ravel() > 0)
                & (np.linalg.norm(prev - back, axis=(1, 2)) < 1.5)
            )
            if active.sum() < 6:
                break
            H, inlier = cv.findHomography(
                pts[active], now.reshape(-1, 2)[active], cv.RANSAC, 1.9
            )
            prev = now
            if H is None or inlier.sum() < 6:
                continue
            pred = rg.project(H, quad)
            area = abs(cv.contourArea(pred)) / max(1, abs(cv.contourArea(quad)))
            if cv.isContourConvex(pred) and 0.15 < area < 8:
                poses[i] = H
    return poses


def finish_green(image, fill, mask, quad):
    """Extend over optically mixed paper edges; blend only on measured tray material."""
    if not np.any(mask):
        return fill, mask
    green = ar.material_pixels(image, "green")
    _h, s, v = cv.split(cv.cvtColor(image, cv.COLOR_BGR2HSV))
    hard = mask > 0
    rim = cv.dilate(mask, np.ones((7, 7), np.uint8)) > 0
    hard |= rim & (s < 75) & (v > 145)
    # Match low-frequency brightness close to the boundary using surface-only samples.
    rim = (cv.dilate(np.uint8(hard), np.ones((17, 17), np.uint8)) > 0) & ~hard & green
    good = rim & ar.material_pixels(fill, "green")
    residual = image.astype(np.float32) - fill.astype(np.float32)
    for sigma in (13,):
        weights = cv.GaussianBlur(good.astype(np.float32), (0, 0), sigma)
        correction = cv.GaussianBlur(residual * good[:, :, None], (0, 0), sigma)
        fill = np.uint8(
            np.clip(fill + correction / np.maximum(0.06, weights[:, :, None]), 0, 255)
        )
    outer = (cv.dilate(np.uint8(hard), np.ones((7, 7), np.uint8)) > 0) & ~hard & green
    dist = cv.distanceTransform(np.uint8(~hard), cv.DIST_L2, 5)
    w = np.clip(1 - dist / 3.5, 0, 1)[:, :, None]
    fill[outer] = np.uint8((fill * w + image * (1 - w))[outer])
    return fill, np.uint8(hard | outer) * 255


def cable_composite(image, fill, visible):
    """Preserve the cable core and recompose the mixed edge against the new tray."""
    _, _, core = ar.chroma_cable(image)
    patch = fill.astype(np.float32)
    allowed = ar.composite(image, patch, visible > 0, np.zeros_like(visible, bool))
    return np.uint8(np.clip(patch, 0, 255)), np.uint8(allowed) * 255, core


def moving_tool(image, background, initial):
    """Extend foreground protection over connected moving surfaces missed by the mask."""
    a = cv.GaussianBlur(image, (3, 3), 0.65).astype(np.int16)
    b = cv.GaussianBlur(background, (3, 3), 0.65).astype(np.int16)
    # A small allowance for camera jitter keeps static high-contrast code edges
    # from joining the moving tool.
    diff = np.min(
        [
            np.max(np.abs(a - np.roll(b, (y, x), (0, 1))), axis=2)
            for y in (-1, 0, 1)
            for x in (-1, 0, 1)
        ],
        axis=0,
    )
    new = cv.morphologyEx(
        np.uint8(diff > 32), cv.MORPH_CLOSE, np.ones((5, 5), np.uint8)
    )
    n, labels = cv.connectedComponents(new)
    near = cv.dilate(np.uint8(initial), np.ones((7, 7), np.uint8)) > 0
    connected = np.bincount(labels[near], minlength=n) > 3
    connected[0] = False
    return initial | connected[labels]


def adjust_reference(image, original, clean, paper, material):
    outside = (cv.dilate(np.uint8(paper), np.ones((25, 25), np.uint8)) > 0) & ~paper
    if material == "green":
        outside &= ar.material_pixels(image, "green") & ar.material_pixels(
            original, "green"
        )
    residual = image.astype(np.float32) - original.astype(np.float32)
    outside &= np.max(np.abs(residual), axis=2) < 72
    offset = np.median(residual[outside], axis=0) if outside.sum() > 20 else 0.0
    return np.uint8(np.clip(clean.astype(np.float32) + offset, 0, 255)), np.uint8(
        np.clip(original.astype(np.float32) + offset, 0, 255)
    )


def register_fixed(image, original, clean, visible):
    """Align the printed reference to the visible ink before transferring its clean pair."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype(np.float32)
    ref = cv.cvtColor(original, cv.COLOR_BGR2GRAY).astype(np.float32)
    y, x = np.where(cv.erode(np.uint8(visible), np.ones((3, 3), np.uint8)) > 0)
    if len(x) < 40:
        return original, clean
    x, y = x[::4], y[::4]
    a = gray[y, x]
    if np.std(a) < 15:
        return original, clean
    # Sample a small search window over the whole visible code group; the
    # trimmed residual ignores clipped paper margins and stray mask pixels.
    best = (np.inf, 0, 0)
    for dx in range(-9, 10):
        for dy in range(-9, 10):
            v = ref[
                np.clip(y - dy, 0, ref.shape[0] - 1),
                np.clip(x - dx, 0, ref.shape[1] - 1),
            ]
            residual = a - v
            error = np.minimum(
                45, np.abs(residual - np.median(residual))
            ).mean() + 0.012 * (dx * dx + dy * dy)
            if error < best[0]:
                best = error, dx, dy
    T = np.float32([[1, 0, best[1]], [0, 1, best[2]]])
    return tuple(
        cv.warpAffine(f, T, gray.shape[::-1], borderMode=cv.BORDER_REPLICATE)
        for f in (original, clean)
    )


def clipped_paper(image, mask, seed_image, seed_mask, transform, quad):
    """Check a boundary fragment against a recently verified source-plane reference."""
    if not (mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()):
        return None
    if mask.sum() < 32 or mask.sum() > 0.35 * abs(cv.contourArea(quad)):
        return None
    size = image.shape[:2][::-1]
    support = cv.warpPerspective(np.uint8(seed_mask), transform, size) > 0
    valid = mask & support
    if valid.sum() < 0.81 * mask.sum():
        return None
    collar = (cv.dilate(np.uint8(mask), np.ones((9, 9), np.uint8)) > 0) & ~mask
    if (collar & ar.material_pixels(image, "green")).sum() < 0.40 * max(
        1, collar.sum()
    ):
        return None
    observed = cv.warpPerspective(seed_image, transform, size)
    errors = np.max(np.abs(observed.astype(np.int16) - image.astype(np.int16)), axis=2)
    if np.median(errors[valid]) > 20 or (errors[valid] < 26).mean() < 0.60:
        return None
    return np.uint8(mask & (cv.dilate(np.uint8(support), ar.K3) > 0)) * 255
