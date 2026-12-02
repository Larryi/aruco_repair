"""Continue two-sided measured substrate bands beneath flat rectangular fills."""

import cv2 as cv
import numpy as np
from appearance import ar

# Canonical coordinates and local paper margins are independent of image orientation.
N = 104
CAN = np.float64([[50, 0, 27], [0, 50, 27], [0, 0, 1]])
INV = np.linalg.inv(CAN)
DIRS = [(np.cos(k * np.pi / 12), np.sin(k * np.pi / 12)) for k in range(12)]
YY, XX = np.indices((N, N), np.float32)


def surface(raw, prior, q, mid, proposal=False):
    side = np.sqrt(abs(cv.contourArea(q)))
    if side < 18:
        return None
    from appearance import rg

    l, t, r, b = rg.polygon_bounds(ar.extent_polygon(q, [0.59] * 4), raw.shape, 2)
    if min(r - l, b - t) < 10:
        return None
    pose = ar.marker_matrix(q - np.float32([l, t]))
    H = CAN @ np.linalg.inv(pose)

    def warp(im):
        return cv.warpPerspective(im, H, (N, N))

    a = warp(raw[t:b, l:r])
    z = warp(prior[t:b, l:r])
    valid = warp(np.full((b - t, r - l), 255, np.uint8)) > 251
    core = (XX > 29) & (YY > 29) & (XX < 75) & (YY < 75) & valid
    if core.sum() < 450:
        return None
    rect = z[core].astype(np.float32)
    color = np.median(rect, axis=0)
    if color.max() - color.min() > 38:
        return None
    deviation = np.max(abs(rect - color), axis=1)
    # This path only repairs a near-constant opaque-looking patch. Genuine
    # textured fills and surfaces whose material cannot be measured bypass it.
    texture = np.max(
        abs(z.astype(np.float32) - cv.GaussianBlur(z.astype(np.float32), (0, 0), 1.5)),
        axis=2,
    )
    if np.percentile(deviation, 65) > 15 or np.percentile(texture[core], 75) > 3:
        return None
    left, top, right, bottom = ar.paper_extent(
        ar.warp_marker(raw[t:b, l:r], q - np.float32([l, t]))
    )
    limits = (27 - 50 * left, 27 - 50 * top, 77 + 50 * right, 77 + 50 * bottom)
    x0, y0, x1, y1 = limits
    hole = (XX >= x0 - 1.5) & (YY >= y0 - 1.5) & (XX <= x1 + 1.5) & (YY <= y1 + 1.5)
    if (hole & valid).sum() < 0.91 * hole.sum():
        return None
    # Compatible surrounding observations lie outside the printed backing
    # and outside edits to neighboring papers. Both sides vote on each band.
    same = np.max(abs(a.astype(np.int16) - z.astype(np.int16)), axis=2) < 22
    ext = valid & same & ~hole
    best = None
    reach = np.float32([2, 4, 6, 8])
    for dx, dy in DIRS:

        def sample(u, v):
            ex = (
                (x1 + 2 - XX) / u
                if u > 1e-4
                else (x0 - 2 - XX) / u
                if u < -0.0001
                else 1e5 + XX * 0
            )
            ey = (
                (y1 + 2 - YY) / v
                if v > 1e-4
                else (y0 - 2 - YY) / v
                if v < -0.0001
                else 1e5 + YY * 0
            )
            step = np.maximum(0, np.minimum(ex, ey)).astype(np.float32)
            total = np.zeros_like(a, np.float32)
            weight = np.zeros_like(XX)
            for dst in reach:
                x = XX + (step + dst) * u
                y = YY + (step + dst) * v
                x = x.astype(np.float32)
                y = y.astype(np.float32)
                ok = cv.remap(np.uint8(ext), x, y, cv.INTER_NEAREST).astype(np.float32)
                sampled = cv.remap(a, x, y, cv.INTER_LINEAR).astype(np.float32)
                total += sampled * ok[:, :, None]
                weight += ok
            return total / np.maximum(1, weight[:, :, None]), weight >= 2, step

        one, ok1, s1 = sample(dx, dy)
        two, ok2, s2 = sample(-dx, -dy)
        valid_pair = ok1 & ok2 & hole
        if valid_pair.sum() < 0.61 * hole.sum():
            continue
        diff = np.max(abs(one - two), axis=2)
        # Substrate structure must continue in phase on opposite sides of the paper.
        g1 = cv.cvtColor(one, cv.COLOR_BGR2GRAY)[valid_pair]
        g2 = cv.cvtColor(two, cv.COLOR_BGR2GRAY)[valid_pair]
        v1 = g1 - g1.mean()
        v2 = g2 - g2.mean()
        corr = np.mean(v1 * v2) / max(1, np.sqrt(np.mean(v1 * v1) * np.mean(v2 * v2)))
        score = (
            np.mean(np.minimum(diff[valid_pair], 60))
            + (1 - corr) * 13
            + 20 * (1 - valid_pair.sum() / hole.sum())
        )
        if best is None or score < best[0]:
            weight = s2 / np.maximum(1, s1 + s2)
            fill = one * weight[:, :, None] + two * (1 - weight[:, :, None])
            confidence = valid_pair * np.clip((52 - diff) / 29, 0, 1)
            best = (score, fill, confidence, corr)
    if best is None:
        return None
    score, fill, conf, corr = best
    if score > 31 or corr < 0.59:
        return None
    # Current prior radiance is the fallback at occlusions and out-of-support pixels.
    dist = cv.distanceTransform(np.uint8(hole), cv.DIST_L2, 5)
    confidence = conf * np.clip(dist / 2, 0, 1)
    # A complete source view establishes that paper is here; retain the colored foreground.
    hsv = cv.cvtColor(a, cv.COLOR_BGR2HSV)
    confidence[
        (hsv[:, :, 1] > 80) | (np.max(abs(z.astype(np.float32) - color), axis=2) > 32)
    ] = 0
    fill = np.clip(fill, color - 60, color + 60)
    if (confidence > 0.5).sum() < 0.55 * core.sum():
        return None
    confidence *= np.clip((31 - score) / 9, 0, 1) * np.clip((corr - 0.59) / 0.22, 0, 1)
    if proposal:
        return (fill - color) * confidence[:, :, None], confidence, color
    W = pose @ INV
    size = (r - l, b - t)
    alpha = cv.warpPerspective(confidence.astype(np.float32), W, size)
    rgb = cv.warpPerspective(
        (fill * confidence[:, :, None]).astype(np.float32), W, size
    )
    dest = prior[t:b, l:r]
    outer = (alpha > 0.015) & ~ar.chroma_cable(raw[t:b, l:r])[1]
    dest[outer] = np.uint8(
        np.clip(np.rint(dest[outer] * (1 - alpha[outer, None]) + rgb[outer]), 0, 255)
    )
    return round(float(score), 2), round(float(corr), 2), int(outer.sum())


class SurfaceBands:
    def __init__(self):
        self.tracks = []

    def apply(self, raw, prior, hit, i):
        # The same ID may appear on different faces. Associate a short track
        # spatially and reject abrupt changes of pose or substrate color.
        q = hit.quad
        self.tracks = [s for s in self.tracks if i - s["last"] <= 3]
        candidates = [
            s
            for s in self.tracks
            if s["id"] == hit.mid and ar.overlaps(q, s["q"]) and s["last"] < i
        ]
        state = (
            min(candidates, key=lambda s: np.linalg.norm(q - s["q"]))
            if candidates
            else None
        )
        if not state:
            state = dict(
                id=hit.mid,
                q=q,
                last=i,
                delta=None,
                key=-100,
                color=None,
                alpha=0,
                age=0,
            )
            self.tracks.append(state)
        state.update(q=q, last=i)
        refresh = i - state["key"] >= 4
        if refresh:
            result = surface(raw, prior, q, hit.mid, True) if not hit.age else None
            state["key"] = i
            state["target"] = None if result is None else result[0]
            if result is not None:
                state["color"] = (
                    result[2]
                    if state["color"] is None
                    else 0.82 * state["color"] + 0.18 * result[2]
                )
                state["visibility"] = result[1]
                state["age"] = 0
            else:
                state["age"] += 1
        prev = state["delta"]
        target = state.get("target")
        if prev is None and target is None:
            return 0
        if prev is None:
            delta = 0.16 * target
            state["alpha"] = 0.16 * state["visibility"]
        elif target is None:
            fade = 1 if state["age"] < 3 else 0.8
            delta = fade * prev
            state["alpha"] *= fade
        else:
            delta = 0.95 * prev + 0.05 * target
            state["alpha"] = 0.95 * state["alpha"] + 0.05 * state["visibility"]
        if np.max(abs(delta)) < 0.8:
            state["delta"] = None
            return 0
        state["delta"] = delta
        from appearance import rg

        l, t, r, b = rg.polygon_bounds(ar.extent_polygon(q, [0.32] * 4), raw.shape, 2)
        if min(r - l, b - t) < 7:
            return 0
        H = ar.marker_matrix(q - np.float32([l, t])) @ INV
        field = cv.warpPerspective(delta, H, (r - l, b - t))
        alpha = cv.warpPerspective(state["alpha"], H, (r - l, b - t))
        local = prior[t:b, l:r]
        orig = raw[t:b, l:r]
        # Rapid changes of material or an entering opaque tool are excluded
        # independently of the previous temporal state.
        mask = (
            np.max(abs(local.astype(np.float32) - state["color"]), axis=2) < 40
        ) & ~ar.chroma_cable(orig)[1]
        field += alpha[:, :, None] * (state["color"] - local.astype(np.float32))
        active = mask & (np.max(abs(field), axis=2) > 1)
        local[active] = np.uint8(
            np.clip(np.rint(local[active].astype(np.float32) + field[active]), 0, 255)
        )
        return int(active.sum())
