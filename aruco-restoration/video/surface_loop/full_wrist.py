"""Planar texture reconstruction on tracked windows and overlap-aware assembly."""

import json, sys, tempfile, subprocess
from pathlib import Path
import cv2 as cv
import numpy as np
from appearance import ar, apply
from neural_reference import prepare, texture
from refine import poses

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "surface_round3"))
from baseline import export
from material import finish


def reference(work, repo):
    records = [
        (json.loads(p.read_text()), p.parent)
        for p in sorted(work.glob("*_wrist_*/meta.json"))
    ]
    groups = []
    for m, folder in records:
        if m["target"] != "clear" or not m["targets"]:
            continue
        if (
            not groups
            or m["view"] != groups[-1][-1][0]["view"]
            or m["first"] > groups[-1][-1][0]["first"] + groups[-1][-1][0]["count"] + 50
        ):
            groups.append([])
        groups[-1].append((m, folder))
    refs = work / "materials"
    refs.mkdir(exist_ok=True)
    manifest = {}
    for group in groups:
        m, folder = max(group, key=lambda row: row[0]["targets"][0]["score"])
        target = refs / (folder.name + ".png")
        if not target.exists():
            dest = prepare(folder, refs)
            command = [
                sys.executable,
                "inference_propainter.py",
                "-i",
                str(dest / "source"),
                "-m",
                str(dest / "mask"),
                "-o",
                str(dest / "output"),
                "--mask_dilation",
                "3",
                "--fp16",
                "--save_frames",
            ]
            with (dest / "model.log").open("w") as log:
                subprocess.run(
                    command, cwd=repo, stdout=log, stderr=subprocess.STDOUT, check=True
                )
            if not cv.imwrite(str(target), texture(dest)):
                raise IOError(target)
        manifest.update({f.name: target.name for _, f in group})
    (refs / "index.json").write_text(json.dumps(manifest))


def window(inputs, work, folder, scratch):
    m = json.loads((folder / "meta.json").read_text())
    dest = scratch / folder.name
    dest.mkdir(exist_ok=True, parents=True)
    if (dest / "data.json").exists():
        return
    entries = {}
    if m["targets"]:
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            base = Path(tmp)
            export(inputs, folder, base)
            n = m["count"]
            frames = [
                cv.imread(str(folder / "frames" / f"{i:03}.jpg")) for i in range(n)
            ]
            masks = np.load(base / (folder.name + "-mask.npz"))["alpha"]
            old = [cv.imread(str(base / "base" / f"{i:03}.png")) for i in range(n)]
            previous, _ = finish(frames, old, masks, folder, m)
            ob = m["targets"][0]
            q = np.float32(ob["q"])
            s = ob["seed"]
            poly = np.float32(ob["paper"])
            _, qs = poses(frames, m, ob, folder / ob["name"])
            ot = [
                np.float32(x)
                for k, x in m["observations"][s]
                if np.linalg.norm(np.float32(x) - q) > 8
            ]
            green = m["target"] == "green"
            learned = (
                None
                if green
                else cv.imread(
                    str(
                        work
                        / "materials"
                        / json.loads((work / "materials/index.json").read_text())[
                            folder.name
                        ]
                    )
                )
            )
            new = apply(frames, previous, masks, qs, s, q, poly, ot, green, learned)
            for j, (im, alpha) in enumerate(zip(new, masks)):
                active = alpha > 0
                if not active.any():
                    continue
                y, x = np.where(active)
                l, t, r, b = (
                    int(x.min()),
                    int(y.min()),
                    int(x.max() + 1),
                    int(y.max() + 1),
                )
                i = j + m["first"]
                roi = np.s_[t:b, l:r]
                arr = np.dstack((im[roi], np.uint8(active[roi]) * 255))
                confidence = min(1, (j + 1) / 19, (n - j) / 19)
                cv.imwrite(str(dest / f"{i:05}.png"), arr)
                entries[i] = [l, t, r, b, confidence]
    (dest / "data.json").write_text(json.dumps(entries))
    print("patches", folder.name, len(entries), flush=True)


def merge(inputs, work, scratch, view, out):
    out.mkdir(parents=True, exist_ok=True)
    specs = [
        s
        for s in json.loads((work / "evaluation.json").read_text())["held_out"]
        if s["view"] == view
    ]
    bounds = {}
    groups = {}
    for s in specs:
        p = scratch / s["name"]
        data = json.loads((p / "data.json").read_text())
        for key, entry in data.items():
            groups.setdefault(int(key), []).append((p, entry))
    for i, parts in groups.items():
        a = np.array([e[:4] for _, e in parts])
        l, t = a[:, :2].min(0)
        r, b = a[:, 2:].max(0)
        mass = np.zeros((b - t, r - l), np.float32)
        color = np.zeros((b - t, r - l, 3), np.float32)
        for d, (x, y, x1, y1, w) in parts:
            im = cv.imread(str(d / f"{i:05}.png"), cv.IMREAD_UNCHANGED)
            roi = np.s_[y - t : y1 - t, x - l : x1 - l]
            w = w * (im[:, :, 3] > 0)
            mass[roi] += w
            color[roi] += im[:, :, :3] * w[:, :, None]
        alpha = (mass > 0).astype(np.uint8) * 255
        arr = np.dstack(
            (
                np.uint8(
                    np.clip(np.rint(color / np.maximum(mass[:, :, None], 1e-6)), 0, 255)
                ),
                alpha,
            )
        )
        cv.imwrite(str(out / f"{i:05}.png"), arr)
        bounds[i] = list(map(int, [l, t, r, b]))
    (out / "patches.json").write_text(
        json.dumps(
            dict(
                source_key=ar.scan_key(inputs / (view + ".mp4"), None),
                bounds=bounds,
                windows=len(specs),
            )
        )
    )
    print(view, "frames refined", len(bounds), flush=True)


if __name__ == "__main__":
    cv.setNumThreads(2)
    if sys.argv[1] == "reference":
        reference(Path(sys.argv[2]), Path(sys.argv[3]).resolve())
    elif sys.argv[1] == "window":
        window(*(Path(k) for k in sys.argv[2:]))
    else:
        merge(
            Path(sys.argv[2]),
            Path(sys.argv[3]),
            Path(sys.argv[4]),
            sys.argv[5],
            Path(sys.argv[6]),
        )
