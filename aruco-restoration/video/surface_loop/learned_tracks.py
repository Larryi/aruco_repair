"""Run bounded GPU batches with resumable per-target completion markers."""

import json, re, subprocess, sys
from pathlib import Path


def run(work, interpreter, sam, points, log):
    specs = json.loads((work / "evaluation.json").read_text())["held_out"]
    prior = log.read_text(errors="replace") if log.exists() else ""
    completed = set(re.findall(r"finished (\S+) \d+ \d+", prior))
    pending = []
    for s in specs:
        name = s["name"]
        folder = work / name
        meta = json.loads((folder / "meta.json").read_text())
        if not meta["targets"]:
            continue
        if (folder / "tracked.ok").exists():
            continue
        if name in completed and all(
            (folder / t["name"] / "points.npz").exists()
            and len(list((folder / t["name"] / "sam").glob("*.png"))) == meta["count"]
            for t in meta["targets"]
        ):
            (folder / "tracked.ok").touch()
            continue
        pending.append(name)
    for offset in range(0, len(pending), 2):
        cases = pending[offset : offset + 2]
        command = [
            interpreter,
            "-u",
            work / "infer.py",
            work,
            "held_out",
            "--sam",
            sam,
            "--points",
            points,
        ]
        for name in cases:
            command += ["--case", name]
        with log.open("a") as out:
            subprocess.run(command, stdout=out, stderr=subprocess.STDOUT, check=True)
        for name in cases:
            (work / name / "tracked.ok").touch()
        print("Finished", *cases, flush=True)


if __name__ == "__main__":
    run(*(Path(v) for v in sys.argv[1:]))
