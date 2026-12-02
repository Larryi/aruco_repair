"""Schedule overlapping learned wrist tracks from source detections and edge context."""

import argparse
import json
from pathlib import Path
import cv2 as cv
import numpy as np
from appearance import ar, rg
from discover import prepare


def schedule(inputs, cache, profile=None):
    specs = []
    if profile is None:
        profile = json.loads(Path(__file__).with_name("scene.json").read_text())
    for view, target in profile.get("wrist_targets", {}).items():
        mid, material = target["id"], target["material"]
        path = inputs / (view + ".mp4")
        ids = profile.get("ids", list(range(50)))
        cache_file = cache / (view + "-edge-detections.json")
        record = json.loads(cache_file.read_text()) if cache_file.exists() else {}
        observations = (
            record["frames"]
            if record.get("key") == ar.scan_key(path, ids)
            else ar.detect(path, ids, cache_file)
        )
        where = []
        for i, (_, frame) in enumerate(rg.decode(path)):
            for k, p in observations[i]:
                if k == mid and (
                    material != "green" or ar.green_collar(frame, np.float32(p))
                ):
                    where.append(i)
                    break
        if not where:
            continue
        pieces = np.split(where, np.flatnonzero(np.diff(where) > 160) + 1)
        for piece in pieces:
            lo = max(0, int(piece[0]) - 84)
            hi = min(len(observations), int(piece[-1]) + 85)
            for start in range(lo, hi, 76):
                end = min(start + 76, hi)
                a = max(0, start - 18)
                b = min(len(observations), end + 18)
                specs.append(
                    dict(
                        view=view,
                        id=mid,
                        target=material,
                        name=f"{view}_{start:05}",
                        first=a,
                        count=b - a,
                        write_first=start,
                        write_end=end,
                    )
                )
    return specs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("inputs", "cache", "work"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    cv.setNumThreads(2)
    args.work.mkdir(exist_ok=True, parents=True)
    specs = schedule(args.inputs, args.cache)
    print("windows", len(specs), flush=True)
    (args.work / "evaluation.json").write_text(
        json.dumps({"held_out": specs}, indent=2)
    )
    (args.work / "infer.py").symlink_to(
        Path(__file__).resolve().parents[1] / "surface_round2/infer.py"
    ) if not (args.work / "infer.py").exists() else None
    for s in specs:
        prepare(args.inputs, args.work, s, args.cache)
