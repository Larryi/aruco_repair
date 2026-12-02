"""Save the previous renderer's lossless pixels for a paired comparison."""

import argparse
import os
import sys
from pathlib import Path
from unittest.mock import patch

import cv2 as cv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "surface_round2"))
import evaluate


def export(inputs, work, output):
    output.mkdir(parents=True, exist_ok=True)

    def save(path, source, pts, bounds, images, masks):
        dest = output / "base"
        dest.mkdir(exist_ok=True)
        for i, im in enumerate(images):
            if not cv.imwrite(str(dest / f"{i:03}.png"), im):
                raise OSError(dest)

    with open(os.devnull, "wb") as sink, patch.object(evaluate, "native_clip", save):
        from types import SimpleNamespace

        evaluate.process(work, inputs, output, SimpleNamespace(stdin=sink))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    cv.setNumThreads(2)
    export(args.inputs, args.work, args.output)
