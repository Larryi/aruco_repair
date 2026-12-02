"""Bidirectional video masks and surface points, starting from automatically decoded paper."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from cotracker.predictor import CoTrackerPredictor
from sam2.build_sam import build_sam2_video_predictor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "surface_pilot"))
from track_mask import track

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("split", choices=["development", "held_out"])
    p.add_argument("--sam", required=True)
    p.add_argument("--points", required=True)
    p.add_argument("--case", action="append", help="Run only named comparison cases")
    args = p.parse_args()
    cv2.setNumThreads(1)
    cases = json.loads(Path(__file__).with_name("evaluation.json").read_text())[
        args.split
    ]
    co = CoTrackerPredictor(checkpoint=args.points, offline=True).eval().cuda()
    sam = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_l.yaml", args.sam)
    with torch.inference_mode():
        for case in cases:
            if args.case and case["name"] not in args.case:
                continue
            base = args.work / case["name"]
            meta = json.loads((base / "meta.json").read_text())
            imgs = sorted((base / "frames").glob("*.jpg"))
            if not imgs:
                continue
            data = np.stack(
                [cv2.cvtColor(cv2.imread(str(i)), cv2.COLOR_BGR2RGB) for i in imgs]
            )
            video = torch.from_numpy(data).permute(0, 3, 1, 2)[None].cuda().float()
            for item in meta["targets"]:
                dest = base / item["name"]
                seed = item["seed"]
                points = np.load(dest / "queries.npz")["points"]
                queries = np.column_stack(
                    (np.full(len(points), seed, np.float32), points)
                )
                traj, vis = co(
                    video,
                    queries=torch.from_numpy(queries)[None].cuda(),
                    backward_tracking=seed > 0,
                )
                np.savez_compressed(
                    dest / "points.npz",
                    points=points,
                    tracks=traj[0].cpu().numpy(),
                    visible=vis[0].cpu().numpy().reshape(len(imgs), -1),
                )
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    track(
                        sam,
                        imgs,
                        seed,
                        cv2.imread(str(dest / "seed.png"), 0) > 0,
                        dest / "sam",
                    )
                # Re-seed on a separately decoded view of the same physical instance.
                # The predicted position disambiguates repeated IDs, independently of timecodes.
                picks = []
                g = traj[0].cpu().numpy()
                v = vis[0].cpu().numpy().reshape(len(imgs), -1)
                qq = np.float32(item["q"])
                side = np.sqrt(abs(cv2.contourArea(qq)))
                for j, obs in enumerate(meta["observations"]):
                    good = v[j].astype(bool)
                    if abs(j - seed) < 15 or good.sum() < 6:
                        continue
                    h, _ = cv2.findHomography(points[good], g[j][good], cv2.RANSAC, 2.5)
                    if h is None:
                        continue
                    center = cv2.perspectiveTransform(qq[None], h)[0].mean(0)
                    for code, raw in obs:
                        poly = np.float32(raw)
                        if (
                            code == item["id"]
                            and np.linalg.norm(poly.mean(0) - center) < 0.40 * side
                            and np.min(poly) > 2
                        ):
                            picks.append((abs(j - seed), j, poly))
                if picks:
                    _, j, qq2 = max(picks, key=lambda x: x[0])
                    tmat = cv2.getPerspectiveTransform(qq, qq2)
                    paper = cv2.perspectiveTransform(
                        np.float32(item["paper"])[None], tmat
                    )[0]
                    anchor = np.zeros(data.shape[1:3], np.uint8)
                    cv2.fillConvexPoly(anchor, np.rint(paper).astype("int32"), 1)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        track(sam, imgs, j, anchor > 0, dest / "alternate")
                    (dest / "alternate.json").write_text(json.dumps({"seed": j}))
                print("finished", case["name"], item["id"], seed, flush=True)
