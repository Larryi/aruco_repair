"""Find a partially eclipsed paper adjoining a material edge using the visible code cells."""

import cv2 as cv
import numpy as np
from appearance import ar
from functools import lru_cache


def envelope(raw):
    b, g, red = cv.split(raw.astype(np.int16))
    material = np.uint8(
        ar.material_pixels(raw, "green") & (g > 66) & (g - red > 17) & (g - b > 1)
    )
    material = cv.morphologyEx(material, cv.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv.findContours(material, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    regions = []
    for c in contours:
        if cv.contourArea(c) < 1200:
            continue
        h = cv.convexHull(c)
        canvas = np.zeros(material.shape, np.uint8)
        cv.fillConvexPoly(canvas, h, 1)
        if material[canvas > 0].mean() < 0.38:
            continue
        regions.append((h, canvas))
    return material, regions


@lru_cache(maxsize=1)
def patterns(ids):
    v = [np.rot90(ar.BITS[k].reshape(6, 6), j).ravel() for k in ids for j in range(4)]
    return np.array(v)


def match(gray, inside, side, edge, e, n, ids):
    # The lower edge and visible side edges are measured in source pixels.
    # Complete the hidden side only to test the printed black/white cells.
    extra = np.linspace(0.5 / 6, 1 - 0.5 / 6, 6)
    fu, fv = np.meshgrid(extra - 0.5, extra - 1)
    best = 0
    for ratio in (0.65, 0.80, 0.95, 1.1, 1.28):
        xy = edge + fu[:, :, None] * side * e + fv[:, :, None] * (side * ratio) * n
        x, y = np.rint(xy).astype(int).reshape(-1, 2).T
        if (
            x.min() < 0
            or x.max() >= gray.shape[1]
            or y.min() < 0
            or y.max() >= gray.shape[0]
        ):
            continue
        seen = inside[y, x] == 0
        if seen.sum() < 10:
            continue
        levels = gray[y[seen], x[seen]]
        low, high = np.percentile(levels, [16, 88])
        if high - low < 52:
            continue
        white = levels > (low + high) * 0.5
        if white.sum() < 2:
            continue
        ref = patterns(ids)[:, seen]
        scores = (white == ref).mean(1)
        best = max(best, float(scores.max()))
    return best


def detect(raw, out, ids=tuple(range(8))):
    material, regions = envelope(raw)
    if not regions:
        return []
    gray = cv.cvtColor(raw, cv.COLOR_BGR2GRAY)
    gl = cv.cvtColor(out, cv.COLOR_BGR2GRAY)
    hsv = cv.cvtColor(raw, cv.COLOR_BGR2HSV)
    results = []
    for hull, inside in regions:
        # Examine only the outside strip along the material boundary.
        xx, yy, ww, hh = cv.boundingRect(hull)
        pad = 65
        l = max(0, xx - pad)
        t = max(0, yy - pad)
        r = min(raw.shape[1], xx + ww + pad)
        b = min(raw.shape[0], yy + hh + pad)
        roi = np.s_[t:b, l:r]
        zone = (cv.dilate(inside[roi], np.ones((59, 59), np.uint8)) > 0) & (
            inside[roi] == 0
        )
        high = cv.dilate(gray[roi], np.ones((13, 13), np.uint8))
        dark = np.uint8(
            zone
            & (gray[roi] < 122)
            & (high.astype(np.int16) - gray[roi] > 47)
            & (hsv[roi][:, :, 1] < 99)
        )
        num, labels, stats, cents = cv.connectedComponentsWithStats(dark)
        poly = cv.approxPolyDP(hull, 2.0, True)[:, 0, :].astype(np.float32)
        for j in range(1, num):
            x, y, w, h, size = stats[j]
            center = cents[j] + [l, t]
            if not (24 <= size <= 2900 and 9 <= max(w, h) <= 89 and min(w, h) >= 4):
                continue
            closest = None
            for p, end in zip(poly, np.roll(poly, -1, axis=0)):
                seg = end - p
                length = np.linalg.norm(seg)
                if length < max(w, h) * 1.25:
                    continue
                e = seg / length
                along = np.dot(center - p, e)
                if along < 0 or along > length:
                    continue
                delta = center - p - along * e
                dist = np.linalg.norm(delta)
                if closest is None or dist < closest[0]:
                    closest = (dist, e, delta / max(0.01, dist))
            if not closest:
                continue
            distance, e, n = closest
            if distance > max(w, h) * 0.64:
                continue
            sy, sx = np.where(labels[y : y + h, x : x + w] == j)
            xy = np.column_stack((sx + x + l, sy + y + t))
            u = xy @ e
            v = xy @ n
            side = np.ptp(u) + 1
            if side < 10 or np.ptp(v) > 0.97 * side or np.ptp(v) < 0.19 * side:
                continue
            bottom = (u.min() + u.max()) * 0.5 * e + v.max() * n
            # The observed ink must still survive in the repaired baseline.
            if (
                np.mean(
                    (gl[xy[:, 1], xy[:, 0]] < 120)
                    & (
                        np.abs(
                            gl[xy[:, 1], xy[:, 0]].astype(np.int16)
                            - gray[xy[:, 1], xy[:, 0]]
                        )
                        < 25
                    )
                )
                < 0.30
            ):
                continue
            score = match(gray, inside, side, bottom, e, n, ids)
            if score < 0.829:
                continue
            # Independent bright margins on both sides distinguish paper from the jaws.
            hue = hsv[xy[:, 1], xy[:, 0], 1]
            if np.median(hue) > 70:
                continue
            R = int(np.ceil(side))
            cx, cy = np.int32(center)
            ya, yb = max(0, cy - R), min(raw.shape[0], cy + R + 1)
            xa, xb = max(0, cx - R), min(raw.shape[1], cx + R + 1)
            gy, gx = np.mgrid[ya:yb, xa:xb]
            du = (gx - bottom[0]) * e[0] + (gy - bottom[1]) * e[1]
            dv = (gx - bottom[0]) * n[0] + (gy - bottom[1]) * n[1]
            sides = (
                (abs(du) > 0.49 * side)
                & (abs(du) < 0.61 * side)
                & (dv < 0)
                & (dv > -0.65 * side)
                & (material[ya:yb, xa:xb] == 0)
            )
            checks = [sides & (du < 0), sides & (du > 0)]
            if any(
                m.sum() < 4
                or np.mean(
                    gray[ya:yb, xa:xb][m] > np.median(gray[xy[:, 1], xy[:, 0]]) + 40
                )
                < 0.69
                for m in checks
            ):
                continue
            results.append(np.float32([bottom, bottom + side * e, bottom + side * n]))
    return results


def aligned_paint(raw, out, q):
    b, P, Q = q
    side = np.linalg.norm(P - b)
    if not 8 < side < 107:
        return 0
    e = (P - b) / side
    n = (Q - b) / max(1, np.linalg.norm(Q - b))
    R = int(np.ceil(1.6 * side))
    cx, cy = np.rint(b).astype(int)
    xa, xb = max(0, cx - R), min(raw.shape[1], cx + R + 1)
    ya, yb = max(0, cy - R), min(raw.shape[0], cy + R + 1)
    if min(xb - xa, yb - ya) < 8:
        return 0
    roi = np.s_[ya:yb, xa:xb]
    src = raw[roi]
    old = out[roi]
    gy, gx = np.indices(src.shape[:2], np.float32)
    du = (gx + xa - b[0]) * e[0] + (gy + ya - b[1]) * e[1]
    dv = (gx + xa - b[0]) * n[0] + (gy + ya - b[1]) * n[1]
    geom = (
        np.clip((0.82 * side - abs(du)) / 1.2, 0, 1)
        * np.clip((0.36 * side - dv) / 1.2, 0, 1)
        * np.clip((dv + 1.05 * side) / 1.2, 0, 1)
    )
    hsv = cv.cvtColor(src, cv.COLOR_BGR2HSV)
    gray = cv.cvtColor(src, cv.COLOR_BGR2GRAY).astype(np.float32)
    chroma = src[:, :, 1].astype(np.float32) - src[:, :, 2]
    local_green = ar.material_pixels(src, "green")
    if (local_green & (abs(du) < 0.8 * side) & (dv < 0)).sum() < side * 2:
        return 0
    # Measure the neutral plastic immediately adjoining both sides of the
    # print. A strip touching the green foreground or the black background
    # cannot provide the radiance of the transparent flange.
    measured = (
        (hsv[:, :, 1] < 100)
        & (chroma < 22)
        & (gray > 43)
        & (gray < 206)
        & (abs(du) > 0.76 * side)
        & (abs(du) < 1.28 * side)
        & (abs(dv) < 0.65 * side)
        & ~local_green
    )
    donors = []
    for sign in (-1, 1):
        ok = measured & (du * sign > 0)
        if ok.sum() < 7:
            continue
        donors.append(np.median(src[ok], axis=0))
    if not donors:
        return 0
    if len(donors) == 1:
        donors = donors * 2
    if np.max(abs(donors[0] - donors[1])) > 72:
        return 0
    mix = np.clip(0.5 + du / (1.75 * side), 0, 1)
    base = donors[0] * (1 - mix[:, :, None]) + donors[1] * mix[:, :, None]
    bg = cv.cvtColor(np.float32(base), cv.COLOR_BGR2GRAY)
    paper = (hsv[:, :, 1] < 112) & (chroma < 32)
    existing = np.max(abs(src.astype(np.int16) - old.astype(np.int16)), axis=2) < 38
    similar = np.ones_like(paper)
    # A bright stripe or print must be visible on the neutral substrate, and
    # has to coincide with the current tracked paper footprint.
    positive = paper & similar & existing & (gray > bg + 25) & (geom > 0.5)
    if positive.sum() < max(9, side * 0.42):
        return 0
    # The visible outer paper margin supplies the lower boundary even when
    # nothing but a narrow white stripe projects beyond the colored occluder.
    component = cv.morphologyEx(
        np.uint8(positive), cv.MORPH_CLOSE, np.ones((3, 3), np.uint8)
    )
    count, lab, stats, _ = cv.connectedComponentsWithStats(component)
    if count < 2:
        return 0
    k = 1 + np.argmax(stats[1:, cv.CC_STAT_AREA])
    sy, sx = np.where(lab == k)
    if np.ptp(du[sy, sx]) < 0.32 * side:
        return 0
    pts = np.column_stack((sx, sy)).astype(np.int32)
    footprint = np.zeros_like(component)
    cv.fillConvexPoly(footprint, cv.convexHull(pts), 255)
    footprint = cv.dilate(footprint, np.ones((3, 3), np.uint8))
    alpha = cv.GaussianBlur(footprint, (3, 3), 0.65).astype(np.float32) / 255
    # Follow the measured local shade wherever the two along-edge samples
    # remain on the neutral material. Use measured side colors at boundaries.
    for sign, color in zip((-1, 1), donors):
        off = sign * side * 0.87 - du
        sample = cv.remap(
            src,
            np.float32(gx + off * e[0]),
            np.float32(gy + off * e[1]),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        ).astype(np.float32)
        valid = np.clip((35 - np.max(abs(sample - color), axis=2)) / 18, 0, 1)
        base += (
            (sample - color)
            * valid[:, :, None]
            * ((1 - mix) if sign < 0 else mix)[:, :, None]
        )
    mask = (
        alpha
        * np.clip((45 - chroma) / 16, 0, 1)
        * np.clip((147 - hsv[:, :, 1].astype(np.float32)) / 23, 0, 1)
    )
    old[:] = np.uint8(np.clip(np.rint(old + mask[:, :, None] * (base - old)), 0, 255))
    return int((mask > 0.5).sum())


def follow(first, second, q):
    center = np.int32(q[0])
    side = np.linalg.norm(q[1] - q[0])
    rad = int(side * 1.8)
    h, w = first.shape
    l, t = np.maximum(center - rad, 0)
    r, b = np.minimum(center + rad + 1, [w, h])
    if min(r - l, b - t) < 25:
        return None
    a = first[t:b, l:r]
    z = second[t:b, l:r]
    p = cv.goodFeaturesToTrack(a, 65, 0.009, 3)
    if p is None or len(p) < 5:
        return None
    to, ok, _ = cv.calcOpticalFlowPyrLK(a, z, p, None, winSize=(17, 17), maxLevel=2)
    back, rev, _ = cv.calcOpticalFlowPyrLK(z, a, to, None, winSize=(17, 17), maxLevel=2)
    use = (
        ok.ravel().astype(bool)
        & rev.ravel().astype(bool)
        & (np.linalg.norm(back - p, axis=(1, 2)) < 0.85)
    )
    if use.sum() < 5:
        return None
    m, mask = cv.estimateAffinePartial2D(
        p[use], to[use], method=cv.RANSAC, ransacReprojThreshold=1.5
    )
    if (
        m is None
        or mask.sum() < 5
        or mask.mean() < 0.48
        or not 0.9 < np.linalg.norm(m[0, :2]) < 1.1
    ):
        return None
    return cv.transform(np.float32(q - [l, t])[None], m)[0] + np.float32([l, t])


class EdgeTracks:
    def __init__(self, ids=tuple(range(8))):
        self.ids = tuple(ids)
        self.prev = None
        self.tracks = []

    def apply(self, raw, out):
        g = cv.cvtColor(raw, cv.COLOR_BGR2GRAY)
        new = []
        pixels = 0
        obs = detect(raw, out, self.ids)
        for p, age in self.tracks:
            nxt = follow(self.prev, g, p)
            if nxt is None:
                continue
            twin = [
                k
                for k, seen in enumerate(obs)
                if np.linalg.norm(nxt[0] - seen[0]) < 0.35 * np.linalg.norm(p[1] - p[0])
            ]
            if twin:
                nxt = 0.58 * nxt + 0.42 * obs.pop(twin[0])
                age = 0
            size = aligned_paint(raw, out, nxt)
            pixels += size
            if size >= 8 or age < 12:
                new.append((nxt, age + 1 if size < 8 else 0))
        for p in obs:
            size = aligned_paint(raw, out, p)
            pixels += size
            if size:
                new.append((p, 0))
        self.prev = g
        self.tracks = new
        return pixels
