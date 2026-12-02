"""Prepare a short source crop for one stable ProPainter texture in plane coordinates."""

import json
from pathlib import Path
import sys
import numpy as np
import cv2 as cv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "surface_round2"))
from discover import ar, rg
from refine import poses, rectified


def prepare(folder, work):
    m = json.loads((folder / "meta.json").read_text())
    obj = m["targets"][0]
    s = obj["seed"]
    frames = [cv.imread(str(p)) for p in sorted((folder / "frames").glob("*.jpg"))]
    _, qs = poses(frames, m, obj, folder / obj["name"])
    q = np.float32(obj["q"])
    poly = np.float32(obj["paper"])
    side = np.sqrt(abs(cv.contourArea(q)))
    w, h = frames[0].shape[1::-1]
    reach = min(w // 2, h // 2, int(np.clip(2.1 * side, 96, 230)))
    l, t = np.clip(np.int32(q.mean(0)) - reach, 0, [w - 2 * reach, h - 2 * reach])
    l, t = int(l), int(t)
    r, b = l + 2 * reach, t + 2 * reach
    ids = [
        i for i in range(max(0, s - 5), min(len(frames), s + 6)) if qs[i] is not None
    ]
    dest = work / m["name"]
    for k in ("source", "mask"):
        (dest / k).mkdir(parents=True, exist_ok=True)
    for j, i in enumerate(ids):
        H = ar.marker_matrix(qs[i]) @ np.linalg.inv(ar.marker_matrix(q))
        polys = [rg.project(H, poly)]
        polys.extend(
            ar.extent_polygon(np.float32(x), [0.19] * 4)
            for _, x in m["observations"][i]
            if np.linalg.norm(np.float32(x) - qs[i]) > 8
        )
        hard = rg.outline(frames[i].shape[:2], polys)
        cv.imwrite(str(dest / "source" / f"{j:03}.png"), frames[i][t:b, l:r])
        cv.imwrite(str(dest / "mask" / f"{j:03}.png"), hard[t:b, l:r])
    (dest / "info.json").write_text(
        json.dumps(
            {"index": ids.index(s), "q": (q - [l, t]).tolist(), "bounds": [l, t, r, b]}
        )
    )
    return dest


def texture(dest):
    m = json.loads((dest / "info.json").read_text())
    im = cv.imread(str(dest / "output/source/frames" / f"{m['index']:04}.png"))
    if im is None:
        raise ValueError("Missing neural texture")
    return rectified(im, np.float32(m["q"]))


if __name__ == "__main__":
    cv.setNumThreads(2)
    for source in sys.argv[2:]:
        prepare(Path(source), Path(sys.argv[1]))
