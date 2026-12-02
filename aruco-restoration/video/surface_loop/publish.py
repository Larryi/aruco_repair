"""Composite verified local refinements into full all-paper videos with source PTS."""

import json, sys
from pathlib import Path
from functools import lru_cache
import cv2 as cv
import numpy as np
from appearance import ar, rg
from plate import stabilize


class Fixed:
    def __init__(self, work, source):
        m = json.loads((work / "fixed.json").read_text())
        self.bounds = m["bounds"]
        if m["source_key"] != ar.scan_key(source, None):
            raise ValueError("Wrong source for fixed correction")
        self.work = work
        self.jobs = np.zeros(m["n"], bool)
        for a, b, s, e in m["jobs"]:
            self.jobs[s:e] = True
        self.clean = cv.imread(str(work / "clean.png"))
        self.paper = cv.imread(str(work / "foot.png"), 0) > 0
        self.bg = cv.imread(str(work / "bg.png"))
        self.tiles = []
        gray = cv.cvtColor(self.bg, cv.COLOR_BGR2GRAY)
        for mid, q in rg.find_tags(gray, rg.make_detector(), None, variants=True):
            region = ar.extent_polygon(q, [0.26] * 4)
            x, y, r, b = rg.polygon_bounds(region, self.paper.shape, 0)
            part = (rg.outline((b - y, r - x), [region - [x, y]]) > 0) & self.paper[
                y:b, x:r
            ]
            if part.any():
                self.tiles.append((x, y, r, b, part, gray[y:b, x:r]))
        self.outer = (
            cv.dilate(self.paper.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        )
        self.raw = np.load(work / "crops.npy", mmap_mode="r")

    @lru_cache(maxsize=9)
    def estimated(self, i):
        if not self.jobs[i]:
            return self.clean
        im = cv.imread(str(self.work / "new" / f"{i:05}.png"))
        if im is None:
            raise IOError(f"Missing contextual inference for frame {i}")
        return im

    def frame(self, i):
        ids = np.clip(np.arange(i - 2, i + 3), 0, len(self.raw) - 1)
        # Retrieve context only when windows have actually been computed.
        ids = [
            j
            if not self.jobs[j] or (self.work / "new" / f"{j:05}.png").is_file()
            else i
            for j in ids
        ]
        fill = (
            stabilize(
                [self.raw[j] for j in ids], [self.estimated(j) for j in ids], self.paper
            )
            if self.jobs[i]
            else self.clean
        )
        if self.jobs[i]:
            gray = cv.cvtColor(self.raw[i], cv.COLOR_BGR2GRAY)
            diff = self.raw[i].astype(np.float32) - self.bg
            known = (~self.outer) & (np.max(abs(diff), axis=2) < 31)
            support = cv.GaussianBlur(known.astype(np.float32), (0, 0), 14)
            shade = cv.GaussianBlur(diff * known[:, :, None], (0, 0), 14) / np.maximum(
                support[:, :, None], 0.05
            )
            adjusted = self.clean.astype(np.float32) + np.clip(shade, -20, 20)
            for x, y, r, b, p, template in self.tiles:
                l = max(0, x - 3)
                t = max(0, y - 3)
                search = gray[
                    t : min(b + 3, gray.shape[0]), l : min(r + 3, gray.shape[1])
                ]
                _, score, _, (dx, dy) = cv.minMaxLoc(
                    cv.matchTemplate(search, template, cv.TM_CCOEFF_NORMED)
                )
                if score < 0.965:
                    continue
                observed = search[dy : dy + b - y, dx : dx + r - x].astype(np.float32)
                a, bq = np.percentile(template[p], [12, 86])
                c, d = np.percentile(observed[p], [12, 86])
                gain = np.clip((d - c) / max(1, bq - a), 0.68, 1.34)
                bias = np.clip(np.median((observed - template * gain)[p]), -43, 43)
                error = cv.blur(
                    abs(observed - template * gain - bias).astype(np.float32), (5, 5)
                )
                # Partly overlapping foreground remains in the temporal model.
                protect = cv.dilate(np.uint8(error > 32), np.ones((7, 7), np.uint8))
                w = (
                    p
                    * np.clip((34 - error) / 8, 0, 1)
                    * (1 - protect)
                    * np.clip((score - 0.965) / 0.018, 0, 1)
                )
                old = fill[y:b, x:r]
                target = adjusted[y:b, x:r]
                fill[y:b, x:r] = np.uint8(
                    np.clip(np.rint(old + w[:, :, None] * (target - old)), 0, 255)
                )
        return fill

    def composite(self, i, im, prior):
        l, t, r, b = self.bounds
        roi = np.s_[t:b, l:r]
        src = im[roi]
        local = prior[roi]
        local[self.outer] = src[self.outer]
        fill = self.frame(i)
        local[self.paper] = fill[self.paper]


class Wrist:
    def __init__(self, path, source, preserve_green=False):
        self.preserve_green = preserve_green
        self.path = path
        m = json.loads((path / "patches.json").read_text())
        if m["source_key"] != ar.scan_key(source, None):
            raise ValueError("Wrong source for wrist correction")
        self.data = {int(i): bounds for i, bounds in m["bounds"].items()}

    def composite(self, i, im, prior):
        if i not in self.data:
            return
        l, t, r, b = self.data[i]
        packed = cv.imread(str(self.path / f"{i:05}.png"), cv.IMREAD_UNCHANGED)
        if packed is None or packed.shape != (b - t, r - l, 4):
            raise ValueError(f"Incomplete patch {i}")
        mask = packed[:, :, 3] > 0
        old = prior[t:b, l:r]
        if (
            self.preserve_green
            and mask.any()
            and ar.material_pixels(packed[:, :, :3], "green")[mask].mean() > 0.55
        ):
            raw = im[t:b, l:r]
            green = ar.material_pixels(old, "green")
            if green[mask].mean() > 0.82:
                return
            same = np.max(abs(raw.astype(np.int16) - old.astype(np.int16)), axis=2) < 32
            ink = ~green & same & mask
            if ink.sum() < max(9, mask.sum() * 0.002):
                return
            bad = cv.dilate(ink.astype(np.uint8), np.ones((7, 7), np.uint8))
            strength = cv.GaussianBlur(bad.astype(np.float32), (0, 0), 1.4) * mask
            old[:] = np.uint8(
                np.clip(
                    np.rint(
                        old
                        + strength[:, :, None]
                        * (packed[:, :, :3].astype(np.float32) - old)
                    ),
                    0,
                    255,
                )
            )
        else:
            old[mask] = packed[:, :, :3][mask]


def render(view, work, source, baseline, dest, residual_scan=None):
    import av

    painter = (
        Fixed(work, source)
        if view == "ego"
        else Wrist(work, source, view == "right_wrist")
    )
    from residual import ResidualPass

    rescue = (
        ResidualPass(source, residual_scan, view == "right_wrist")
        if residual_scan is not None
        else None
    )
    # The baseline contains all other labels and the blank sticker. Decode its
    # own PTS and check every frame when using its untouched regions.
    with av.open(str(baseline)) as cap, av.open(str(source)) as cap2:
        prev = cap.streams.video[0]
        prev.codec_context.thread_count = 3
        it = iter(cap.decode(prev))
        st = cap2.streams.video[0]
        times = sorted(
            [p.pts * st.time_base for p in cap2.demux(st) if p.pts is not None]
        )

        def one(i, time, frame):
            f = next(it)
            if f.pts * f.time_base != times[i]:
                raise ValueError(f"Baseline clock mismatch {i}")
            base = f.to_ndarray(format="bgr24")
            painter.composite(i, frame, base)
            if rescue:
                rescue.apply(frame, base)
            return base

        n = rg.render(source, dest, one)
        if n != len(times) or next(it, None) is not None:
            raise ValueError("Frame counts disagree")
    if rescue and rescue.edge_events:
        dest.with_suffix(".edge.json").write_text(json.dumps(rescue.edge_events))
    if rescue:
        dest.with_suffix(".residual.json").write_text(
            json.dumps(
                dict(
                    corrected_frames=rescue.frames,
                    corrected_instances=rescue.targets,
                    corrected_pixels=rescue.pixels,
                    measured_band_frames=rescue.flat_frames,
                    edge_fragment_frames=len(rescue.edge_events),
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    cv.setNumThreads(2)
    render(sys.argv[1], *(Path(p) for p in sys.argv[2:]))
