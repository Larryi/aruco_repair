"""Surface-registered appearance, visible paper matting and temporally shared texture."""

import cv2 as cv
import numpy as np
from discover import ar, pl, rg
from scipy.ndimage import distance_transform_edt, median_filter


def level(image):
    return cv.cvtColor(image, cv.COLOR_BGR2GRAY)


def poses(frames, meta, obj, directory):
    q = np.float32(obj["q"])
    seed = obj["seed"]
    data = np.load(directory / "points.npz")
    raw = pl.relative_poses(
        data["points"], data["tracks"], data["visible"], seed, q, frames[0].shape
    )
    original = [None if h is None else rg.project(h, q) for h in raw]
    measured = []
    for i, obs in enumerate(meta["observations"]):
        near = [
            np.float32(x)
            for k, x in obs
            if k == obj["id"]
            and original[i] is not None
            and ar.overlaps(np.float32(x), original[i])
        ]
        measured.append(
            min(near, key=lambda a: np.linalg.norm(a - original[i])) if near else None
        )
    # A stationary rack can remain registered even when every queried point is on the gripper.
    local = []
    for obs in meta["observations"]:
        same = [
            np.float32(x)
            for k, x in obs
            if k == obj["id"] and np.max(np.abs(np.float32(x) - q)) < 4.0
        ]
        if same:
            local.append(same[0])
    detections = np.array(
        local if meta["target"] == "rack" else [a for a in measured if a is not None]
    )
    stationary = (
        len(detections) >= 3
        and (len(detections) > len(frames) * 0.09 or meta["target"] == "rack")
        and np.percentile(np.linalg.norm(detections - q, axis=2), 94) < 2.8
    )
    if stationary:
        refined = [np.median(detections, axis=0).astype(np.float32)] * len(frames)
    else:
        refined = []
        for estimate, hit in zip(original, measured):
            if estimate is None:
                refined.append(hit)
                continue
            delta = 0 if hit is None else hit - estimate
            # CoTracker supplies the pose when a clipped detector snaps a corner onto the frame.
            refined.append(
                estimate + (0.45 * delta if np.max(np.abs(delta)) < 3.0 else 0)
            )
        smooth = refined.copy()
        for i in range(1, len(smooth) - 1):
            if any(x is None for x in refined[i - 1 : i + 2]):
                continue
            center = 0.25 * refined[i - 1] + 0.5 * refined[i] + 0.25 * refined[i + 1]
            if np.max(np.abs(center - refined[i])) < 1.15:
                smooth[i] = center
        refined = smooth
    return original, refined


def rectified(image, q, interpolation=cv.INTER_LINEAR):
    return cv.warpPerspective(
        image,
        pl.UV @ np.linalg.inv(ar.marker_matrix(q)),
        (pl.SIZE, pl.SIZE),
        flags=interpolation,
    )


def clear_reference(image, q, poly, other_quads):
    rect = rectified(image, q)
    present = rectified(np.ones(image.shape[:2], np.uint8), q) > 0
    exclusions = rg.outline(
        image.shape[:2],
        [poly] + [ar.extent_polygon(x, [0.21] * 4) for x in other_quads],
    )
    forbidden = rectified(exclusions, q) > 0
    safe = present & ~forbidden
    valid = cv.erode(np.uint8(safe), np.ones((5, 5), np.uint8)) > 0
    foot = rectified(rg.outline(image.shape[:2], [poly]), q) > 0
    dist = cv.distanceTransform(np.uint8(~foot), cv.DIST_L2, 5)
    collar = valid & (dist < 24)
    if collar.sum() < 12:
        collar = valid
    if not collar.any():
        raise ValueError("No observed clear material beside seed")
    center = np.median(rect[collar], axis=0)
    deviation = np.max(np.abs(rect.astype(float) - center), axis=2)
    keep = (
        valid
        & (deviation < max(28, min(65, np.percentile(deviation[collar], 80))))
        & (dist < 90)
    )
    if keep.sum() < 20:
        keep = collar
    # Interpolate visible shading from both sides. A single plane washes out curved plastic.
    weights = keep.astype(np.float32)
    low = np.zeros_like(rect, np.float32)
    ready = np.zeros(foot.shape, bool)
    for sigma in (8, 16, 32, 64):
        mass = cv.GaussianBlur(weights, (0, 0), sigma)
        num = cv.GaussianBlur(
            rect.astype(np.float32) * weights[:, :, None], (0, 0), sigma
        )
        take = (mass > 0.015) & ~ready
        low[take] = num[take] / mass[take, None]
        ready |= take
    low[~ready] = center
    # Replicate a coherent neighboring patch with continuity at its joins. Keep the
    # high-frequency residual small enough not to import an edge of a neighboring label.
    grain = rect.astype(np.float32) - cv.GaussianBlur(
        rect.astype(np.float32), (0, 0), 3.5
    )
    energy = np.mean(np.abs(grain), axis=2)
    target_energy = np.clip(np.median(energy[keep]) * 1.8, 1.5, 6.0)
    choice = None
    for radius in (18, 13, 9, 6):
        k = 2 * radius + 1
        mass = cv.boxFilter(np.float32(keep), -1, (k, k), borderType=cv.BORDER_CONSTANT)
        texture = cv.boxFilter(energy, -1, (k, k))
        score = np.abs(texture - target_energy) + 0.012 * dist
        score[mass < 0.997] = np.inf
        if np.isfinite(score).any():
            y, x = np.unravel_index(np.argmin(score), score.shape)
            choice = grain[y - radius : y + radius + 1, x - radius : x + radius + 1]
            break
    if choice is not None:
        patch = np.concatenate((choice, choice[:, ::-1]), axis=1)
        patch = np.concatenate((patch, patch[::-1]), axis=0)
        yy, xx = np.indices(foot.shape)
        low += np.clip(patch[yy % patch.shape[0], xx % patch.shape[1]], -13.0, 13.0)
    a = np.s_[64:320, 64:320]
    low[a] = ar.grid_lines(rect[a], low[a].copy(), foot[a], keep[a])
    return np.uint8(np.clip(low, 0, 255)), keep


def reference_print(seed, q, poly, mid):
    source = rectified(seed, q)
    paper = (
        rg.outline(
            (pl.SIZE, pl.SIZE),
            [rg.project(pl.UV @ np.linalg.inv(ar.marker_matrix(q)), poly)],
        )
        > 0
    )
    observed = rectified(np.ones(seed.shape[:2], np.uint8), q) > 0
    code = np.pad(
        np.where(ar.BITS[mid].reshape(6, 6), 255, 0).astype(np.uint8),
        1,
        constant_values=255,
    )
    transform = pl.UV @ np.linalg.inv(np.float64([[6, 0, 0.5], [0, 6, 0.5], [0, 0, 1]]))
    pattern = cv.warpPerspective(
        code, transform, (pl.SIZE, pl.SIZE), flags=cv.INTER_NEAREST, borderValue=255
    )
    for light in (False, True):
        area = (pattern == 255) == light
        core = (cv.erode(np.uint8(area), np.ones((5, 5), np.uint8)) > 0) & paper
        if core.sum() < 12:
            continue
        known = core & observed
        if known.sum() < 4:
            continue
        center = np.median(source[known], axis=0)
        error = np.max(np.abs(source.astype(float) - center), axis=2)
        corrupted = core & (error > 48)
        source[corrupted] = center
    return source, paper


def paper_alpha(im, expected, foot, sam, quad, mid):
    visible = (sam > 0) & foot
    if visible.sum() < 7:
        return np.zeros(foot.shape, np.float32)
    gray = level(im)
    score, _ = ar.code_evidence(gray, quad, mid, ~visible)
    # Independent agreement with expected ink and backing must have spatial support.
    f = level(expected)
    dark_cut, light_cut = np.percentile(f[foot], [29, 77])
    dark = visible & (f < dark_cut + 7)
    light = visible & (f > light_cut - 7)
    local = (
        dark.sum() > 3
        and light.sum() > 3
        and np.median(gray[light]) - np.median(gray[dark]) > 36
    )
    matched = np.abs(gray.astype(float) - f)
    small = np.mean(matched[visible] < 28) > 0.68 and np.sum(visible) < 0.3 * max(
        1, abs(cv.contourArea(quad))
    )
    # Keep a clipped margin when the same bright surface appears in the projected seed.
    edge = (
        visible[0].any()
        or visible[-1].any()
        or visible[:, 0].any()
        or visible[:, -1].any()
    )
    if score < 0.68 and not local and not (small and edge):
        return np.zeros(foot.shape, np.float32)
    agree = np.maximum(0.0, 1.0 - matched / 48.0).astype(np.float32)
    inward = cv.distanceTransform(np.uint8(visible), cv.DIST_L2, 5)
    outward = cv.distanceTransform(np.uint8(~visible), cv.DIST_L2, 5)
    # Fill omitted ink or backing only if it touches accepted paper and its RGB agrees.
    radius = np.clip(np.sqrt(abs(cv.contourArea(quad))) * 0.065, 2.4, 7.0)
    rgb_err = np.max(np.abs(im.astype(np.int16) - expected.astype(np.int16)), axis=2)
    fringe = (outward < radius) & foot & (rgb_err < 30)
    # Widen into small coherent holes surrounded by paper. Do not cross a gripper boundary.
    accepted = visible | fringe
    stable = cv.GaussianBlur(agree, (0, 0), 1.1) > 0.48
    accepted &= stable | (inward > 2.5) | (fringe & (outward < 2))
    edge_dist = cv.distanceTransform(np.uint8(accepted), cv.DIST_L2, 5)
    alpha = np.clip(edge_dist / 1.5, 0, 1)
    alpha[(accepted) & (matched < 23)] = 1
    return alpha.astype(np.float32)


def track_texture(frames, quads, semantic, uv, material):
    # Estimate a smooth exposure correction in surface coordinates from real material
    # adjoining this paper. Use the same texels across time, including across mask gaps.
    corrections = []
    for im, q, sam in zip(frames, quads, semantic):
        if q is None:
            corrections.append(np.zeros(3))
            continue
        view = rectified(im, q)
        hole = rectified(np.uint8(sam), q) > 0
        extent = np.zeros(hole.shape, np.uint8)
        cv.rectangle(extent, (128, 128), (256, 256), 1, -1)
        ring = (
            (cv.dilate(extent, np.ones((27, 27), np.uint8)) > 0) & (extent == 0) & ~hole
        )
        visible = rectified(np.ones(im.shape[:2], np.uint8), q) > 0
        ring &= visible
        if material == "green":
            ring &= ar.material_pixels(view, "green") & ar.material_pixels(uv, "green")
        delta = view.astype(np.float32) - uv.astype(np.float32)
        ring &= np.max(np.abs(delta), axis=2) < 46
        corrections.append(
            np.median(delta[ring], axis=0) if ring.sum() > 24 else np.full(3, np.nan)
        )
    gain = np.array(corrections)
    for k in range(3):
        valid = np.isfinite(gain[:, k])
        ids = np.arange(len(gain))
        gain[:, k] = np.interp(ids, ids[valid], gain[valid, k]) if valid.any() else 0.0
    return median_filter(gain, size=(5, 1), mode="nearest").clip(-30, 30)


def stabilized_fill(uv, q, size, delta, velocity):
    # Sample subpixel motion in the texture to avoid a sharper synthetic surface than its surroundings.
    u = np.float32(uv) + delta.astype(np.float32)
    if velocity is None:
        return pl.project_texture(u, q, size)
    length = np.max(np.linalg.norm(velocity, axis=1))
    amount = min(0.30, 2.0 / max(1, length))
    if length < 0.8:
        return pl.project_texture(u, q, size)
    return (
        0.5 * pl.project_texture(u, q, size)
        + 0.25 * pl.project_texture(u, q + velocity * amount, size)
        + 0.25 * pl.project_texture(u, q - velocity * amount, size)
    )


def fuse_semantics(im, expected, foot, quad, primary, alternate, observation, mid):
    """Locate verified paper fringes even when propagation stops or switches identity."""
    known = primary & foot
    residual = np.max(np.abs(im.astype(np.int16) - expected.astype(np.int16)), axis=2)
    if alternate is not None:
        proposed = alternate & foot
        agree = residual < 35
        # Combine both directions near appearance-supported boundaries.
        known |= proposed & (cv.dilate(np.uint8(agree), ar.K3) > 0)
    if observation:
        gray = level(im)
        actual = next(
            (
                np.float32(x)
                for k, x in observation
                if k == mid
                and np.linalg.norm(np.float32(x) - quad, axis=1).mean() < 3.5
            ),
            None,
        )
        if actual is not None and ar.code_evidence(gray, actual, mid)[0] > 0.89:
            # An intact code gives evidence for pixels with ink OR backing.
            known |= foot & (residual < 38)
    return known


def temporal_masks(frames, quads, footprints, alphas):
    """Recover isolated omissions only when source spectra and both neighboring edits agree."""
    result = list(alphas)
    for i in range(1, len(frames) - 1):
        q = quads[i]
        if any(x is None for x in quads[i - 1 : i + 2]):
            continue
        now = frames[i]
        size = now.shape[1::-1]
        support = np.ones(now.shape[:2], bool)
        for j in (i - 1, i + 1):
            h = ar.marker_matrix(q) @ np.linalg.inv(ar.marker_matrix(quads[j]))
            other = cv.warpPerspective(frames[j], h, size)
            close = (
                np.max(np.abs(now.astype(np.int16) - other.astype(np.int16)), axis=2)
                < 17
            )
            support &= (cv.warpPerspective(alphas[j], h, size) > 0.85) & close
        result[i] = np.maximum(alphas[i], np.float32(support & footprints[i]))
    return result


def foreground_opacity(image, background, mask):
    """Estimate fractional tool coverage on the transition between the moving tool and paper."""
    fg = np.uint8(mask > 0)
    inside = cv.distanceTransform(fg, cv.DIST_L2, 5)
    outside = cv.distanceTransform(1 - fg, cv.DIST_L2, 5)
    core = inside >= 3.0
    if not core.any():
        return fg.astype(np.float32)
    # Nearest colors are sampled inside the observed tool in this frame.
    ij = distance_transform_edt(~core, return_distances=False, return_indices=True)
    foreground = image[ij[0], ij[1]].astype(np.float32)
    delta = foreground - background.astype(np.float32)
    obs = image.astype(np.float32) - background
    norm = np.sum(delta * delta, axis=2)
    opacity = np.clip(np.sum(obs * delta, axis=2) / np.maximum(100, norm), 0, 1)
    error = np.max(np.abs(obs - delta * opacity[:, :, None]), axis=2)
    prior = np.clip(0.5 + (inside - outside) / 4.0, 0, 1)
    estimate = np.where((norm > 600) & (error < 24), opacity, prior)
    estimate[inside >= 4] = 1
    estimate[outside >= 5] = 0
    return np.float32(estimate)


def static_composite(image, background, clean, foot, alpha, opacity):
    # Unmix against the measured unoccluded print at mixed edge pixels. This
    # retains actual gripper reflections instead of drawing the clean rack over them.
    current = image.astype(np.float32)
    plate = background.astype(np.float32)
    close = np.max(np.abs(current - plate), axis=2)
    grow = cv.dilate(np.uint8(alpha > 0.5), np.ones((11, 11), np.uint8)) > 0
    visible = np.maximum(alpha, np.float32(foot & grow & (close < 23)))
    # A moving shadow darkens both ink and paper. Recover a printed edge only
    # when its local contrast pattern survives in the original RGB video.
    # The foreground predictor alone can group that shadow with the gripper.
    raw = level(image).astype(np.float32)
    printed = level(background).astype(np.float32)

    def mean(value):
        return cv.boxFilter(value, -1, (7, 7))

    a, b = mean(raw), mean(printed)
    va = np.maximum(0, mean(raw * raw) - a * a)
    vb = np.maximum(0, mean(printed * printed) - b * b)
    covariance = mean(raw * printed) - a * b
    slope = covariance / np.maximum(vb, 1.0)
    remaining = np.maximum(0.0, va - slope * covariance)
    same_edge = (
        (covariance > 0.96 * np.sqrt(va * vb))
        & (vb > 140)
        & (slope > 0.42)
        & (slope < 1.4)
        & (remaining < 58)
        & (np.abs(a - slope * b) < 39)
        & foot
    )
    if same_edge.any():
        near = distance_transform_edt(~same_edge, return_indices=True)
        dist, ij = near
        predicted = slope[ij[0], ij[1]] * printed + (a - slope * b)[ij[0], ij[1]]
        error = np.abs(raw - predicted)
        evidence = (
            np.clip((4.5 - dist) / 2.0, 0, 1)
            * np.clip((15.0 - error) / 7.0, 0, 1)
            * foot
        )
        visible = np.maximum(visible, evidence.astype(np.float32))
        opacity = np.minimum(opacity, 1 - evidence)
    visible *= np.float32(foot)
    mixed = (opacity > 0) & (opacity < 1) & (visible > 0)
    final_alpha = visible * (1 - opacity)
    result = current * (1 - final_alpha[:, :, None]) + clean * final_alpha[:, :, None]
    result[mixed] = (
        current[mixed] + (clean[mixed] - plate[mixed]) * final_alpha[mixed, None]
    )
    return np.uint8(np.clip(result, 0, 255)), final_alpha


def temporal_color(images, frames, quads, masks):
    """Filter only jointly editable texels with mutually consistent observed appearance."""
    baseline = [x.copy() for x in images]
    for i, (q, m) in enumerate(zip(quads, masks)):
        if q is None or not m.any():
            continue
        yy, xx = np.where(m)
        l, r = xx.min(), xx.max() + 1
        t, b = yy.min(), yy.max() + 1
        roi = np.s_[t:b, l:r]
        size = (int(r - l), int(b - t))
        bias = np.float64([[1, 0, -l], [0, 1, -t], [0, 0, 1]])
        transform = bias @ ar.marker_matrix(q)
        color = baseline[i][roi].astype(np.float32)
        total = color.copy()
        mass = np.ones(color.shape[:2], np.float32)
        original = frames[i][roi].astype(np.int16)
        for j in range(max(0, i - 2), min(len(quads), i + 3)):
            if j == i or quads[j] is None:
                continue
            h = transform @ np.linalg.inv(ar.marker_matrix(quads[j]))
            valid = cv.warpPerspective(np.uint8(masks[j]) * 255, h, size) > 245
            src = cv.warpPerspective(frames[j], h, size)
            error = np.max(np.abs(src.astype(np.int16) - original), axis=2)
            sample = cv.warpPerspective(baseline[j], h, size).astype(np.float32)
            gain = (
                (0.8 if abs(i - j) == 1 else 0.42)
                * valid
                * np.clip(1 - error / 35.0, 0.0, 1.0)
            )
            # Trust small exposure changes more than disparate faces or specularities.
            gain *= np.clip(1 - np.max(np.abs(sample - color), axis=2) / 45.0, 0.0, 1.0)
            total += sample * gain[:, :, None]
            mass += gain.astype(np.float32)
        images[i][roi][m[roi]] = np.uint8(
            np.clip(np.rint(total / mass[:, :, None]), 0, 255)
        )[m[roi]]
