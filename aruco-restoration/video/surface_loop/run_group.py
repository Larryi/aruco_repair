"""Run source-timed removal and optional scene-specific texture refinement on three RGB videos."""

import argparse, hashlib, json
from pathlib import Path
import cv2 as cv
from appearance import ar
from audit import audit
from track_windows import schedule, prepare
from full_wrist import reference, window, merge
from fixed_view import setup, infer
from publish import render

HERE = Path(__file__).resolve().parent
VIEWS = ("ego", "left_wrist", "right_wrist")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "work", "output"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--profile", type=Path, help="Optional material and rack profile for this scene"
    )
    p.add_argument(
        "--atlas", type=Path, help="Directory of registered per-view NPZ files"
    )
    p.add_argument("--propainter", type=Path, default=HERE.parents[2] / "ProPainter")
    p.add_argument("--tracker-python", type=Path)
    p.add_argument("--points", type=Path)
    p.add_argument("--sam", type=Path)
    for view in VIEWS:
        p.add_argument("--baseline-" + view.replace("_", "-"), dest=view, type=Path)
    args = p.parse_args()
    cv.setNumThreads(2)
    profile = json.loads(args.profile.read_text()) if args.profile else {}
    ids = profile.get("ids", list(range(50)))
    sources = {v: args.inputs.resolve() / (v + ".mp4") for v in VIEWS}
    if any(
        (args.output / (v + ".mp4")).resolve() == source
        for v, source in sources.items()
    ):
        p.error("Choose an output directory different from the input videos.")
    keys = {v: ar.scan_key(path, ids) for v, path in sources.items()}
    provenance = dict(
        version=1,
        tracking_weights={
            k: ar.scan_key(v, None)
            for k, v in (("sam", args.sam), ("points", args.points))
            if v
        },
        sources=keys,
        profile=profile,
        atlas={
            v: ar.scan_key(args.atlas / (v + ".npz"), None)
            for v in VIEWS
            if args.atlas and (args.atlas / (v + ".npz")).exists()
        },
    )
    tag = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()[
        :16
    ]
    work = args.work.resolve() / tag
    work.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    cache = work / "cache"
    cache.mkdir(exist_ok=True)
    tracks = work / "tracks"
    tracks.mkdir(exist_ok=True)
    specs = []
    if profile.get("wrist_targets"):
        if not all([args.tracker_python, args.points, args.sam]):
            p.error(
                "Tracked material refinement needs --tracker-python, --points and --sam."
            )
        specs = schedule(args.inputs, cache, profile)
        for s in specs:
            prepare(args.inputs, tracks, s, cache)
        if specs:
            (tracks / "evaluation.json").write_text(json.dumps({"held_out": specs}))
            script = tracks / "infer.py"
            if not script.exists():
                script.symlink_to(HERE.parent / "surface_round2/infer.py")
            from learned_tracks import run

            run(
                tracks,
                args.tracker_python,
                args.sam,
                args.points,
                tracks / "inference.log",
            )
            reference(tracks, args.propainter.resolve())
    for view in VIEWS:
        raw = sources[view]
        atlas = (
            args.atlas / (view + ".npz")
            if args.atlas and (args.atlas / (view + ".npz")).exists()
            else None
        )
        baseline = getattr(args, view)
        scan = cache / (view + "-edge-detections.json")
        if baseline is None:
            baseline = work / "base" / (view + "_repaired.mp4")
            ar.process(
                raw,
                baseline,
                ids,
                scan,
                atlas,
                view == "ego" and bool(profile.get("ego_group")),
            )
        out = args.output / (view + ".mp4")
        if view == "ego" and profile.get("ego_group"):
            if atlas is None:
                p.error("The registered Ego surface needs --atlas.")
            fixed = work / "fixed"
            setup(raw, atlas, profile["ego_group"], fixed)
            infer(fixed, args.propainter.resolve())
            render(view, fixed, raw, baseline, out)
        else:
            subset = [s for s in specs if s["view"] == view]
            patches = work / "patches" / view
            parts = work / "parts"
            parts.mkdir(exist_ok=True)
            if subset:
                for s in subset:
                    window(args.inputs, tracks, tracks / s["name"], parts)
                merge(args.inputs, tracks, parts, view, patches)
            else:
                patches.mkdir(exist_ok=True, parents=True)
                (patches / "patches.json").write_text(
                    json.dumps(dict(source_key=ar.scan_key(raw, None), bounds={}))
                )
            if not scan.exists():
                ar.detect(raw, ids, scan)
            green = (
                profile.get("wrist_targets", {}).get(view, {}).get("material")
                == "green"
            )
            render(
                "right_wrist" if green else "moving", patches, raw, baseline, out, scan
            )
        audit(raw, out, 5, out.with_suffix(".json"))
    (args.output / "source.json").write_text(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
