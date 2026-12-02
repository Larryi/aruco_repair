"""Discover paper seeds in RGB frames. Sample selection lives in evaluation.json."""

import argparse
import json
import sys
from pathlib import Path

import av
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "surface_pilot"))
import plane as pl
from retrieve import retrieve

ar, rg = pl.ar, pl.rg


def frame_range(path, first, count):
    with av.open(str(path)) as cap:
        stream = cap.streams.video[0]
        times = sorted(p.pts for p in cap.demux(stream) if p.pts is not None)[
            first : first + count
        ]
        cap.seek(times[0], stream=stream)
        frames = []
        for fr in cap.decode(stream):
            if fr.pts < times[0]:
                continue
            if fr.pts > times[-1]:
                break
            assert fr.pts == times[len(frames)]
            frames.append(fr.to_ndarray(format="bgr24"))
        assert len(frames) == len(times)
        return frames, times


def discover(frames):
    finder = rg.make_detector()
    pars = finder.getDetectorParameters()
    pars.minDistanceToBorder = 1
    pars.adaptiveThreshWinSizeMax = 53
    finder.setDetectorParameters(pars)
    tracks = []
    for i, im in enumerate(frames):
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        obs = rg.find_tags(gray, finder, range(50), variants=False)
        assigned = set()
        for mid, q in obs:
            score, _ = ar.code_evidence(gray, q, mid)
            if score < 0.82:
                continue
            side = np.sqrt(abs(cv.contourArea(q)))
            if side < 14:
                continue
            xy = q.mean(axis=0)
            candidates = []
            for j, tr in enumerate(tracks):
                if tr["id"] != mid or j in assigned:
                    continue
                prev = tr["observations"][-1]
                age = i - prev[0]
                if age > 10:
                    continue
                pq = prev[1]
                dist = np.linalg.norm(xy - pq.mean(0)) / side
                if dist < min(1.6, 0.45 + 0.12 * age):
                    candidates.append((dist, j))
            if candidates:
                j = min(candidates)[1]
            else:
                j = len(tracks)
                tracks.append({"id": int(mid), "observations": []})
            assigned.add(j)
            tile = ar.warp_marker(im, q)
            paper = ar.extent_polygon(q, ar.paper_extent(tile))
            h, w = gray.shape
            edge = min(
                paper[:, 0].min(),
                paper[:, 1].min(),
                w - 1 - paper[:, 0].max(),
                h - 1 - paper[:, 1].max(),
            )
            sharp = np.std(
                cv.Laplacian(cv.cvtColor(tile, cv.COLOR_BGR2GRAY), cv.CV_32F)
            )
            rank = float(
                2 * score
                + np.clip(edge / side, 0, 0.45)
                + 0.28 * np.log1p(min(sharp, 40))
                + 0.25 * np.log(side)
            )
            tracks[j]["observations"].append((i, q, rank, bool(ar.green_collar(im, q))))
    return [t for t in tracks if len(t["observations"]) >= 2]


def select_targets(tracks, spec):
    # Select the named surfaces for comparison AFTER detecting all instances.
    def best(t):
        return max(t["observations"], key=lambda o: o[2])

    def center(t):
        return np.median([o[1].mean(0) for o in t["observations"]], axis=0)

    def scale(t):
        return np.median(
            [np.sqrt(abs(cv.contourArea(o[1]))) for o in t["observations"]]
        )

    if spec["target"] == "rack":
        groups = []
        for t in tracks:
            if t["id"] != 0:
                continue
            group = []
            for k in [0, 1, 2, 5]:
                near = [
                    x
                    for x in tracks
                    if x["id"] == k
                    and np.linalg.norm(center(x) - center(t)) < 2.4 * scale(t)
                ]
                if near:
                    group.append(
                        min(near, key=lambda x: np.linalg.norm(center(x) - center(t)))
                    )
            groups.append(
                (len(group), sum(len(x["observations"]) for x in group), group)
            )
        return max(groups, key=lambda g: g[:2])[2] if groups else []
    choices = [t for t in tracks if t["id"] == spec["id"]]
    if spec["target"] == "green":
        choices = [
            t for t in choices if np.mean([o[3] for o in t["observations"]]) > 0.5
        ]
    return (
        [max(choices, key=lambda t: (len(t["observations"]), best(t)[2]))]
        if choices
        else []
    )


def library(source, mid, material, cache):
    # All anchor locations come from source content. Cached full-video scans are optional.
    record = json.loads(cache.read_text()) if cache and cache.is_file() else None
    cached_ids = record.get("key", {}).get("allowed_ids") if record else None
    valid_cache = (
        record
        and (cached_ids is None or mid in cached_ids)
        and record.get("key") == ar.scan_key(source, cached_ids)
    )
    if not valid_cache:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            obs = ar.detect(source, list(range(50)), Path(tmp) / "scan.json")
    else:
        obs = record["frames"]
    candidates = []
    for i, frame in enumerate(obs):
        if i % 18:
            continue
        for k, quad in frame:
            if k != mid:
                continue
            q = np.float32(quad)
            if q.min() < 5:
                continue
            candidates.append((i, q))
    # Limit duplicate views of a stationary object by its scale, rotation and image position.
    exemplars = []
    seen = set()
    for i, q in candidates:
        side = np.sqrt(abs(cv.contourArea(q)))
        delta = q[1] - q[0]
        angle = np.arctan2(delta[1], delta[0])
        x, y = q.mean(0)
        binning = (
            int(x // 65),
            int(y // 65),
            int(angle * 5),
            int(np.log(max(1, side)) * 5),
        )
        if binning in seen:
            continue
        image = frame_range(source, i, 1)[0][0]
        if image.shape[1] - q[:, 0].max() < 6 or image.shape[0] - q[:, 1].max() < 6:
            continue
        if material == "green" and not ar.green_collar(image, q):
            continue
        seen.add(binning)
        exemplars.append((image, q))
    return exemplars


def prepare(inputs, work, spec, cache_dir=None):
    im, pts = frame_range(
        inputs / (spec["view"] + ".mp4"), spec["first"], spec["count"]
    )
    tracks = discover(im)
    targets = select_targets(tracks, spec)
    if not targets and spec["target"] != "rack":
        cache = (
            cache_dir / (spec["view"] + "-edge-detections.json") if cache_dir else None
        )
        refs = library(
            inputs / (spec["view"] + ".mp4"), spec["id"], spec["target"], cache
        )
        recovered = retrieve(im, refs, spec["id"], ar, rg, spec["target"])
        if recovered is not None:
            targets = [recovered]
            tracks.append(recovered)
    folder = work / spec["name"]
    folder.mkdir(parents=True, exist_ok=True)
    seedlog = {
        "all_instances": [
            {
                "id": t["id"],
                "n": len(t["observations"]),
                "first": t["observations"][0][0],
                "last": t["observations"][-1][0],
            }
            for t in tracks
        ]
    }
    if not targets:
        (folder / "meta.json").write_text(
            json.dumps(dict(**spec, pts=pts, targets=[], **seedlog))
        )
        return
    corners = np.concatenate([o[1] for t in targets for o in t["observations"]])
    h, w = im[0].shape[:2]
    pad = int(np.clip(np.max(np.ptp(corners, axis=0)) * 0.7, 110, 260))
    l, t = np.maximum(np.floor(corners.min(0)).astype(int) - pad, 0)
    r, b = np.minimum(np.ceil(corners.max(0)).astype(int) + pad, [w, h])
    if spec["target"] != "rack":
        l, t, r, b = 0, 0, w, h
    bounds = list(map(int, [l, t, r, b]))
    offset = np.float32([l, t])
    frames = folder / "frames"
    frames.mkdir(exist_ok=True)
    for i, pic in enumerate(im):
        cv.imwrite(
            str(frames / f"{i:03}.jpg"), pic[t:b, l:r], [cv.IMWRITE_JPEG_QUALITY, 99]
        )
    allobs = [[] for _ in im]
    for tr in tracks:
        for i, q, _, _ in tr["observations"]:
            allobs[i].append([tr["id"], (q - offset).tolist()])
    result = []
    for j, item in enumerate(targets):
        i, q, score, _ = max(item["observations"], key=lambda o: o[2])
        q = q - offset
        source = im[i][t:b, l:r]
        quad = ar.extent_polygon(q, ar.paper_extent(ar.warp_marker(source, q)))
        mask = rg.outline(source.shape[:2], [quad])
        dest = folder / f"target{j}"
        dest.mkdir(exist_ok=True)
        cv.imwrite(str(dest / "seed.png"), mask)
        pts_query = pl.seed_points(
            source, q, "green" if spec["target"] == "green" else "clear"
        )
        ids = np.linspace(0, len(pts_query) - 1, min(150, len(pts_query))).astype(int)
        np.savez(dest / "queries.npz", points=pts_query[ids], seed=i)
        result.append(
            {
                "id": item["id"],
                "seed": i,
                "q": q.tolist(),
                "paper": quad.tolist(),
                "name": dest.name,
                "score": score,
                "origin": item.get("origin", "direct"),
            }
        )
    (folder / "meta.json").write_text(
        json.dumps(
            dict(
                **spec,
                pts=pts,
                bounds=bounds,
                targets=result,
                observations=allobs,
                **seedlog,
            )
        )
    )
    print(spec["name"], bounds, [(a["id"], a["seed"]) for a in result], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("split", choices=["development", "held_out"])
    p.add_argument("--cache-dir", type=Path)
    args = p.parse_args()
    cv.setNumThreads(2)
    for spec in json.loads(Path(__file__).with_name("evaluation.json").read_text())[
        args.split
    ]:
        prepare(args.inputs, args.work, spec, args.cache_dir)
