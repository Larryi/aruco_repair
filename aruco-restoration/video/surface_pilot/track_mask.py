"""Propagate one paper or foreground seed with SAM2Long, in both time directions."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from sam2.build_sam import build_sam2_video_predictor


def track(predictor, images, seed, mask, output):
    output.mkdir(exist_ok=True, parents=True)
    for order in (list(range(seed, len(images))), list(range(seed, -1, -1))):
        if len(order) == 1:
            cv2.imwrite(str(output / f"{seed:03}.png"), mask.astype(np.uint8) * 255)
            continue
        # This upstream implementation expects the seed to have local index zero.
        with TemporaryDirectory() as tmp:
            for local, index in enumerate(order):
                (Path(tmp) / f"{local:05}.jpg").symlink_to(images[index].resolve())
            state = predictor.init_state(
                tmp, offload_video_to_cpu=True, offload_state_to_cpu=True
            )
            state.update(num_pathway=3, iou_thre=0.1, uncertainty=2)
            predictor.add_new_mask(state, 0, 1, mask)
            _, logits = predictor.propagate_in_video(state)
            for index, scores in zip(order, logits, strict=True):
                pixels = (scores[0, 0] > 0).cpu().numpy().astype(np.uint8) * 255
                cv2.imwrite(str(output / f"{index:03}.png"), pixels)
            del state, logits
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "jobs", nargs="+", help="JSON list of jobs with frames, mask, seed and output"
    )
    args = parser.parse_args()
    import json

    predictor = build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_l.yaml", args.checkpoint
    )
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for filename in args.jobs:
            for job in json.loads(Path(filename).read_text()):
                print(job["output"], flush=True)
                track(
                    predictor,
                    sorted(Path(job["frames"]).glob("*.jpg")),
                    job["seed"],
                    cv2.imread(job["mask"], cv2.IMREAD_GRAYSCALE) > 0,
                    Path(job["output"]),
                )
