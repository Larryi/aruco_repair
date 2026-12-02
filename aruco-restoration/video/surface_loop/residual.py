"""Remove surviving source-verified ink islands inside tracked, otherwise repaired papers."""

import cv2 as cv
import numpy as np
from appearance import ar, rg

SIZE = 96
M = np.float64([[56, 0, 20], [0, 56, 20], [0, 0, 1]])
MI = np.linalg.inv(M)
uv = np.indices((SIZE, SIZE))[::-1]
unit = (uv - 20) / 56
core = np.all((unit >= 0) & (unit < 1), axis=0)
bits = np.clip((unit * 6).astype(int), 0, 5)
kern = np.ones((3, 3), np.uint8)


def correct(raw, prior, mid, q, direct=True):
    side = np.sqrt(abs(cv.contourArea(q)))
    if side < 12:
        return 0
    poly = ar.extent_polygon(q, [0.30] * 4)
    l, t, r, b = rg.polygon_bounds(poly, raw.shape, 3)
    if min(r - l, b - t) < 7:
        return 0
    roi = np.s_[t:b, l:r]
    pose = ar.marker_matrix(np.float32(q - np.float32([l, t])))
    h = M @ np.linalg.inv(pose)

    def warp(im):
        return cv.warpPerspective(im, h, (SIZE, SIZE), flags=cv.INTER_LINEAR)

    a = warp(raw[roi])
    z = warp(prior[roi])
    valid = warp(np.full(prior[roi].shape[:2], 255, np.uint8)) > 250
    lum = cv.cvtColor(a, cv.COLOR_BGR2GRAY).astype(np.float32)
    level = cv.cvtColor(z, cv.COLOR_BGR2GRAY).astype(np.float32)
    white = np.reshape(ar.BITS[mid], (6, 6))[bits[1], bits[0]]
    dark = core & ~white
    if (valid & core).any() and ar.material_pixels(z, "green")[
        valid & core
    ].mean() > 0.82:
        return 0
    black = valid & dark
    light = valid & core & white
    if black.sum() < 65 or light.sum() < 35:
        return 0
    ink = np.median(lum[black])
    back = np.median(lum[light])
    if back - ink < 52:
        return 0
    low = (lum < ink + 0.25 * (back - ink)) & dark
    # The baseline must actually contain matching ink. Dark protected tools
    # crossing a paper do not generally reproduce both polarities of the grid.
    same = np.max(abs(a.astype(np.int16) - z.astype(np.int16)), axis=2) < 25
    fg = (
        valid
        & core
        & (np.max(abs(a.astype(np.int16) - z.astype(np.int16)), axis=2) > 28)
    )
    near = np.max(np.maximum(-unit, unit - 1), axis=0) < 0.19
    ring = valid & ~near
    measured = level[fg] if fg.sum() > 100 else level[ring]
    if measured.size < 40:
        return 0
    typical = np.median(measured)
    seed = valid & low & same & (level < typical - 28)

    # A component also has to match in the original three channels, including
    # any locally visible white islands. Remove its antialiased ink boundary.
    pale = (lum > back - 0.21 * (back - ink)) & (~core | white)
    bright = valid & near & pale & same & (level > typical + 32)
    if seed.sum() < 10:
        if not direct or bright.sum() < 24 or fg.sum() < 0.30 * (near & valid).sum():
            return 0
        seed = bright
    pigment = (low | (pale & (level > typical + 13))) & near & valid & same
    diff = cv.absdiff(level, lum)
    structure = (
        cv.Sobel(lum, cv.CV_32F, 1, 0) ** 2 + cv.Sobel(lum, cv.CV_32F, 0, 1) ** 2
    ) > 75**2
    oldgrad = (
        cv.Sobel(level, cv.CV_32F, 1, 0) ** 2 + cv.Sobel(level, cv.CV_32F, 0, 1) ** 2
    ) > 65**2
    edges = cv.dilate(np.uint8(seed), np.ones((7, 7), np.uint8)) > 0
    if (edges & structure & oldgrad & (diff < 23)).sum() < 5:
        return 0
    avoid = ar.chroma_cable(a)[1]
    m = cv.dilate(np.uint8(pigment), kern) > 0
    m &= valid & ~avoid
    # Only connect verified ink and backing remnants on this paper, leaving
    # surrounding face and other markers as independent measurements.
    m = cv.morphologyEx(np.uint8(m), cv.MORPH_CLOSE, kern)
    uncertain = cv.dilate(m, np.ones((5, 5), np.uint8))
    fill = cv.inpaint(z, uncertain, 4, cv.INPAINT_TELEA)
    H = pose @ MI
    size = (r - l, b - t)
    alpha = cv.warpPerspective(uncertain.astype(np.float32), H, size)
    rgba = fill.astype(np.float32) * uncertain[:, :, None]
    delta = cv.warpPerspective(rgba, H, size)
    active = alpha > 0.015
    protect = ar.chroma_cable(raw[roi])[1]
    active &= ~protect
    if active.any():
        target = prior[roi]
        target[active] = np.uint8(
            np.clip(
                np.rint(
                    target[active].astype(np.float32) * (1 - alpha[active, None])
                    + delta[active]
                ),
                0,
                255,
            )
        )
    return int(active.sum())


class ResidualPass:
    def __init__(self, source, cache, correct_flat=False):
        import json

        record = json.loads(cache.read_text())
        if record["key"] != ar.scan_key(source, record["key"]["allowed_ids"]):
            raise ValueError("Residual detection cache belongs to another video")
        self.tracks = ar.BufferedTracks(source, record["frames"], extended=False)
        from bands import SurfaceBands

        self.bands = SurfaceBands() if correct_flat else None
        from edge_paper import EdgeTracks

        self.edges = (
            EdgeTracks(record["key"]["allowed_ids"] or range(50))
            if correct_flat
            else None
        )
        self.edge_events = []
        self.index = 0
        self.flat_frames = 0
        self.frames = 0
        self.pixels = 0
        self.targets = 0

    def apply(self, raw, prior):
        changed = 0
        flat = 0
        for hit in self.tracks.pop():
            count = correct(raw, prior, hit.mid, hit.quad, not hit.age)
            if self.bands:
                flat += self.bands.apply(raw, prior, hit, self.index)
            self.targets += int(count > 0)
            changed += count
        self.frames += int(changed > 0)
        self.pixels += changed
        self.flat_frames += int(flat > 0)
        if self.edges:
            pixels = self.edges.apply(raw, prior)
            if pixels:
                self.edge_events.append(
                    [
                        self.index,
                        pixels,
                        [
                            [round(float(x), 1) for x in q[0]]
                            for q, _ in self.edges.tracks
                        ],
                    ]
                )
        self.index += 1
