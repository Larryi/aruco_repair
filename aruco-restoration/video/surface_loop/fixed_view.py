"""Local, content-guided ProPainter refinement of a registered fixed camera surface."""

import json, subprocess, sys
from pathlib import Path
import cv2 as cv
import numpy as np
from plate import guide
from appearance import ar, rg
from foreground import plate as median_plate


def setup(source, atlas_path, group, work):
    sprites = [
        s
        for s in ar.Atlas(atlas_path, True).sprites
        if s.group == group and s.fixed is not None
    ]
    if not sprites:
        raise ValueError("Missing registered material samples")
    polys = [p + s.start for s in sprites for p in s.polys]
    with __import__("av").open(str(source)) as f:
        stream = f.streams.video[0]
        size = np.array([stream.width, stream.height])
        n = stream.frames or sum(p.pts is not None for p in f.demux(stream))
    corners = np.concatenate(polys)
    lo = np.maximum(np.int32(corners.min(0)) - 60, 0)
    hi = np.minimum(np.int32(corners.max(0)) + 61, size)
    lo = lo // 2 * 2
    hi = np.minimum(lo + ((hi - lo + 7) // 8 * 8), size)
    l, t = map(int, lo)
    r, b = map(int, hi)
    w, h = r - l, b - t
    if min(w, h) < 24:
        raise ValueError("The registered group falls outside this camera view.")
    bg = median_plate(source, (l, t, r, b))
    clean = bg.copy()
    foot = np.zeros((h, w), np.uint8)
    for s in sprites:
        xy = np.int32(s.start) - lo
        H = np.float32([[1, 0, xy[0]], [0, 1, xy[1]]])
        select = rg.outline((h, w), [p + xy for p in s.polys])
        select = cv.dilate(select, np.ones((3, 3), np.uint8))
        fill = cv.warpAffine(s.fixed, H, (w, h))
        clean[select > 0] = fill[select > 0]
        foot |= select
    work.mkdir(parents=True, exist_ok=True)
    actual = rg.find_tags(
        cv.cvtColor(bg, cv.COLOR_BGR2GRAY), rg.make_detector(), None, variants=True
    )
    anchors = [s for s in sprites if s.anchor is not None]
    matched = sum(
        any(
            mid == s.mid and np.linalg.norm((s.anchor + s.start - lo - q).mean(0)) < 4.0
            for mid, q in actual
        )
        for s in anchors
    )
    if not anchors or matched < max(1, len(anchors) // 2):
        raise ValueError(
            "The fixed reference does not register to the source. Use the image-tracked base or supply a reference of this setup."
        )
    for name, im in [("bg", bg), ("clean", clean), ("foot", foot)]:
        cv.imwrite(str(work / (name + ".png")), im)
    raw = np.lib.format.open_memmap(work / "crops.npy", "w+", np.uint8, (n, h, w, 3))
    score = []
    paper = foot > 0
    by, bx = np.where(paper)
    box = np.s_[
        max(0, by.min() - 6) : min(h, by.max() + 7),
        max(0, bx.min() - 6) : min(w, bx.max() + 7),
    ]
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-threads",
        "3",
        "-i",
        str(source),
        "-filter_threads",
        "1",
        "-vf",
        f"crop={w}:{h}:{l}:{t},settb=1/30,setpts=N",
        "-enc_time_base",
        "1/30",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as ff:
        for i in range(n):
            data = ff.stdout.read(w * h * 3)
            if len(data) != w * h * 3:
                raise RuntimeError(f"Missing source frame {i}")
            im = np.frombuffer(data, np.uint8).reshape(h, w, 3)
            raw[i] = im
            # Score only the connected disagreements large enough to include moving geometry.
            diff = np.max(
                abs(im[box].astype(np.int16) - bg[box].astype(np.int16)), axis=2
            )
            hard = (
                cv.morphologyEx(
                    np.uint8(diff > 27), cv.MORPH_OPEN, np.ones((3, 3), np.uint8)
                )
                > 0
            )
            score.append(int((hard & paper[box]).sum()))
        assert not ff.stdout.read(1) and ff.wait() == 0
    raw.flush()
    active = np.asarray(score) > max(25, paper.sum() * 0.006)
    nearby = cv.dilate(np.uint8(active)[None], np.ones((1, 13), np.uint8))[0] > 0
    runs = np.split(
        np.where(nearby)[0], np.where(np.diff(np.where(nearby)[0]) > 1)[0] + 1
    )
    jobs = []
    for run in runs:
        if not len(run):
            continue
        for start in range(int(run[0]), int(run[-1]) + 1, 70):
            stop = min(start + 70, int(run[-1]) + 1)
            jobs.append([max(0, start - 9), min(n, stop + 9), start, stop])
    meta = dict(
        bounds=[l, t, r, b],
        n=n,
        source_key=ar.scan_key(source, None),
        jobs=jobs,
        active_frames=int(nearby.sum()),
        group=group,
    )
    (work / "fixed.json").write_text(json.dumps(meta, indent=2))
    print(
        "Prepared",
        n,
        "frames,",
        meta["active_frames"],
        "requiring contextual inference,",
        len(jobs),
        "chunks",
        flush=True,
    )


def hydrate(raw, bg, clean, paper, start, end, job):
    for k in ("source", "mask"):
        (job / k).mkdir(parents=True, exist_ok=True)
    has_unknown = False
    for i in range(start, end):
        im, m = guide(raw[i], bg, clean, paper)
        has_unknown |= bool(m.any())
        cv.imwrite(str(job / "source" / f"{i - start:04}.png"), im)
        cv.imwrite(str(job / "mask" / f"{i - start:04}.png"), m)
    return has_unknown


def repair_speck(im, raw, foot):
    # Generated bright islands completely surrounded by dark opaque jaws may be
    # rejected when the corresponding raw pixels are also dark and homogeneous.
    lum = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    orig = cv.cvtColor(raw, cv.COLOR_BGR2GRAY)
    dark = (lum < 69) & (orig < 71)
    filled = (
        cv.morphologyEx(
            np.uint8(dark),
            cv.MORPH_CLOSE,
            cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13)),
        )
        > 0
    )
    islands = np.uint8(
        filled & ~dark & (orig < 65) & (lum > orig.astype(np.int16) + 22) & foot
    )
    count, lab, stats, _ = cv.connectedComponentsWithStats(islands)
    for j in range(1, count):
        if stats[j, cv.CC_STAT_AREA] > 135:
            continue
        region = lab == j
        ring = (cv.dilate(np.uint8(region), np.ones((5, 5), np.uint8)) > 0) & ~region
        if ring.any() and (dark[ring].mean() > 0.71):
            im[region] = raw[region]
    return im


def infer(work, repo, only=None):
    import tempfile, time

    m = json.loads((work / "fixed.json").read_text())
    raw = np.load(work / "crops.npy", mmap_mode="r")
    bg, clean, foot = [
        cv.imread(str(work / (k + ".png")), 0 if k == "foot" else 1)
        for k in ("bg", "clean", "foot")
    ]
    paper = foot > 0
    outdir = work / "new"
    outdir.mkdir(exist_ok=True)
    for j, (a, b, s, e) in enumerate(m["jobs"]):
        if only is not None and not any(s <= x < e for x in only):
            continue
        flag = outdir / f"{s:05}.done"
        if flag.exists():
            continue
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            dest = Path(tmp)
            needed = hydrate(raw, bg, clean, paper, a, b, dest)
            if needed:
                cmd = [
                    sys.executable,
                    "inference_propainter.py",
                    "-i",
                    str(dest / "source"),
                    "-m",
                    str(dest / "mask"),
                    "-o",
                    str(dest / "out"),
                    "--mask_dilation",
                    "1",
                    "--raft_iter",
                    "12",
                    "--fp16",
                    "--save_frames",
                ]
                for attempt in range(5):
                    log_path = work / "last_inference.log"
                    with log_path.open("w") as log:
                        status = subprocess.run(
                            cmd, cwd=repo, stdout=log, stderr=subprocess.STDOUT
                        )
                    if status.returncode == 0:
                        break
                    if "CUDA out of memory" not in log_path.read_text() or attempt == 4:
                        status.check_returncode()
                    print("GPU occupied; retrying unfinished chunk", s, flush=True)
                    time.sleep(12)
            for i in range(s, e):
                src = (
                    dest / "out/source/frames" if needed else dest / "source"
                ) / f"{i - a:04}.png"
                im = cv.imread(str(src))
                if im is None:
                    raise ValueError(src)
                im = repair_speck(im, raw[i], paper)
                cv.imwrite(str(outdir / f"{i:05}.png"), im)
        flag.touch()
        if j % 5 == 0:
            print("fixed camera", j + 1, "/", len(m["jobs"]), flush=True)


if __name__ == "__main__":
    cv.setNumThreads(2)
    if sys.argv[1] == "prepare":
        setup(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], Path(sys.argv[5]))
    else:
        infer(
            Path(sys.argv[2]),
            Path(sys.argv[3]).resolve(),
            [int(k) for k in sys.argv[4:]] or None,
        )
