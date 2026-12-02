import argparse
import json
import subprocess
from pathlib import Path

import av
import cv2 as cv
import numpy as np
from discover import ROOT, ar, pl, rg
from refine import (
    clear_reference,
    foreground_opacity,
    fuse_semantics,
    level,
    paper_alpha,
    poses,
    rectified,
    reference_print,
    stabilized_fill,
    static_composite,
    temporal_color,
    temporal_masks,
    track_texture,
)


def fixed_uv(global_quad, mid):
    atlas = ar.Atlas(ROOT / "texture_atlas/ego.npz", True)
    options = [
        s
        for s in atlas.sprites
        if s.mid == mid and s.anchor is not None and s.fixed is not None
    ]
    if not options:
        return None
    s = min(options, key=lambda s: np.linalg.norm(s.anchor + s.start - global_quad))
    if np.linalg.norm((s.anchor + s.start).mean(0) - global_quad.mean(0)) > 24:
        return None
    return rectified(s.fixed, s.anchor)


def control_clear(im, q, paper):
    hard = rg.outline(im.shape[:2], [paper]) > 0
    ring = (cv.dilate(np.uint8(hard), np.ones((15, 15), np.uint8)) > 0) & ~hard
    low, high = np.percentile(im[ring].mean(1), [15, 85])
    ring &= (im.mean(2) > low) & (im.mean(2) < high)
    fit = ar.robust_plane(im, ring)
    if fit is None:
        fit = np.broadcast_to(np.median(im[hard], axis=0), im.shape)
    return rectified(np.uint8(np.clip(fit, 0, 255)), q)


def texture_probes(image, quad, paper, other_quads):
    # Hide measured clear material near the physical paper. The estimator sees a
    # printed target in the hole, and both methods are scored against the original.
    _, keep = clear_reference(image, quad, paper, other_quads)
    matrix = ar.marker_matrix(quad) @ np.linalg.inv(pl.UV)
    samples = []
    occupied = []
    for radius in (14, 10, 8):
        valid = (
            cv.erode(
                np.uint8(keep), np.ones((2 * radius + 7, 2 * radius + 7), np.uint8)
            )
            > 0
        )
        y, x = np.where(valid)
        if not len(x):
            continue
        order = np.argsort((x - 192) ** 2 + (y - 192) ** 2)
        for j in order:
            cx, cy = x[j], y[j]
            if any(np.hypot(cx - px, cy - py) < 2.5 * radius for px, py in occupied):
                continue
            coords = rg.project(
                matrix,
                np.float32(
                    [
                        [cx - radius, cy - radius],
                        [cx + radius, cy - radius],
                        [cx + radius, cy + radius],
                        [cx - radius, cy + radius],
                    ]
                ),
            )
            if abs(cv.contourArea(coords)) < 55:
                continue
            hold = rg.outline(image.shape[:2], [coords]) > 0
            inner = cv.erode(np.uint8(hold), np.ones((3, 3), np.uint8)) > 0
            if inner.sum() < 20:
                continue
            fake = image.copy()
            fake[hold] = [30, 30, 35]
            color, _ = clear_reference(fake, coords, coords, [quad, *other_quads])
            flat = control_clear(fake, coords, coords)
            err = []
            for texture in [flat, color]:
                prediction = pl.project_texture(texture, coords, image.shape[1::-1])
                err.append(
                    float(np.abs(prediction[inner].astype(float) - image[inner]).mean())
                )
            samples.append(
                {
                    "center": np.rint(coords.mean(0)).astype(int).tolist(),
                    "pixels": int(inner.sum()),
                    "rgb_mae": np.round(err, 3).tolist(),
                }
            )
            occupied.append((cx, cy))
            if len(samples) == 3:
                return samples
    return samples


def draw_panel(images, title):
    cells = []
    for im in images:
        h, w = im.shape[:2]
        s = min(460 / w, 350 / h)
        a, b = round(s * w), round(s * h)
        panel = np.zeros((350, 460, 3), np.uint8) + 25
        x, y = (460 - a) // 2, (350 - b) // 2
        panel[y : y + b, x : x + a] = cv.resize(
            im, (a, b), interpolation=cv.INTER_CUBIC if s > 1 else cv.INTER_AREA
        )
        cells.append(panel)
    panel = np.vstack((np.full((48, 1840, 3), 25, np.uint8), np.hstack(cells)))
    cv.putText(panel, title, (10, 17), 0, 0.5, (234, 234, 234), 1, cv.LINE_AA)
    for k, tag in enumerate(
        ["Source", "Tracking control / previous fill", "Actual edit mask", "Candidate"]
    ):
        cv.putText(
            panel, tag, (8 + 460 * k, 41), 0, 0.55, (188, 230, 216), 1, cv.LINE_AA
        )
    return panel


def native_clip(path, source, pts, bounds, candidate, masks):
    """Export this targeted trial on the original camera canvas and playback clock."""
    l, t, r, b = bounds
    with av.open(str(source)) as inp, av.open(str(path), "w") as out:
        src = inp.streams.video[0]
        dest = out.add_stream("libx264", rate=src.guessed_rate or 30)
        dest.width, dest.height = src.width, src.height
        dest.pix_fmt = "yuv420p"
        dest.options = {"crf": "15", "preset": "fast"}
        dest.codec_context.time_base = src.time_base
        dest.time_base = src.time_base
        inp.seek(pts[0], stream=src)
        n = 0
        for f in inp.decode(src):
            if f.pts < pts[0]:
                continue
            if n == len(pts):
                break
            assert f.pts == pts[n]
            canvas = f.to_ndarray(format="bgr24")
            active = masks[n] > 0
            canvas[t:b, l:r][active] = candidate[n][active]
            output = av.VideoFrame.from_ndarray(canvas, format="bgr24")
            output.pts = f.pts - pts[0]
            output.time_base = src.time_base
            for packet in dest.encode(output):
                out.mux(packet)
            n += 1
        assert n == len(pts)
        for packet in dest.encode():
            out.mux(packet)


def rates(frames, ctrl, candidate, semantic, quads):
    fixed = np.zeros(3)
    aligned = np.zeros(3)
    prev = None
    prev_uv = None
    for im, c, z, m, q in zip(frames, ctrl, candidate, semantic, quads):
        mask = m > 0
        g = [level(a) for a in [im, c, z]]
        if prev:
            pg, pm = prev
            ok = (pm | mask) & (cv.absdiff(pg[0], g[0]) < 4)
            fixed += [
                ok.sum(),
                ((cv.absdiff(pg[1], g[1]) > 12) & ok).sum(),
                ((cv.absdiff(pg[2], g[2]) > 12) & ok).sum(),
            ]
        prev = g, mask
        if q is None:
            prev_uv = None
            continue
        uv = [rectified(v, q) for v in g]
        m2 = rectified(np.uint8(mask), q) > 0
        if prev_uv:
            pg, pm = prev_uv
            ok = (pm & m2) & (cv.absdiff(pg[0], uv[0]) < 6)
            aligned += [
                ok.sum(),
                int(cv.absdiff(pg[1], uv[1])[ok].sum()),
                int(cv.absdiff(pg[2], uv[2])[ok].sum()),
            ]
        prev_uv = uv, m2
    return {
        "fixed_jump_percent": (fixed[1:] * 100 / max(1, fixed[0])).round(3).tolist(),
        "surface_aligned_mae": (aligned[1:] / max(1, aligned[0])).round(3).tolist(),
        "pixel_pairs": [int(fixed[0]), int(aligned[0])],
    }


def process(d, inputs, output, video):
    meta = json.loads((d / "meta.json").read_text())
    targets = meta["targets"]
    n = meta["count"]
    name = meta["name"]
    if not targets:
        return {"missing_seed": True, "frames": n}
    frames = [cv.imread(str(p)) for p in sorted((d / "frames").glob("*.jpg"))]
    controls = [a.copy() for a in frames]
    news = [a.copy() for a in frames]
    active = [np.zeros(a.shape[:2], np.uint8) for a in frames]
    reports = []
    crops = []
    label = meta["target"]
    tool = sorted((d / "foreground").glob("*.png"))
    bg = cv.imread(str(d / "printed-background.png")) if tool else None
    opacities = [
        foreground_opacity(im, bg, cv.imread(str(p), 0)) for im, p in zip(frames, tool)
    ]
    for obj in targets:
        sub = d / obj["name"]
        q = np.float32(obj["q"])
        s = obj["seed"]
        im = frames[s]
        poly = np.float32(obj["paper"])
        sam = [cv.imread(str(f), 0) > 0 for f in sorted((sub / "sam").glob("*.png"))]
        assert len(sam) == n
        orig, new = poses(frames, meta, obj, sub)
        pseudo = []
        if label == "green":
            try:
                uv, _ = pl.green_texture(im, q)
            except ValueError:
                uv, _ = clear_reference(im, q, poly, [])
            olduv = uv
        else:
            uv = (
                fixed_uv(q + np.float32(meta["bounds"][:2]), obj["id"])
                if label == "rack"
                else None
            )
            olduv = uv if uv is not None else control_clear(im, q, poly)
            if uv is None:
                others = [
                    np.float32(x)
                    for k, x in meta["observations"][s]
                    if np.linalg.norm(np.float32(x) - q) > 6
                ]
                uv, _ = clear_reference(im, q, poly, others)
                if label == "clear":
                    pseudo = texture_probes(im, q, poly, others)
        expected, hard = reference_print(im, q, poly, obj["id"])
        color = track_texture(frames, new, sam, uv, label)
        alternate = [
            cv.imread(str(f), 0) > 0 for f in sorted((sub / "alternate").glob("*.png"))
        ]
        alphas = []
        footprints = []
        for i, (frame, q1) in enumerate(zip(frames, new)):
            blank = np.zeros(frame.shape[:2], bool)
            if q1 is None:
                footprints.append(blank)
                alphas.append(np.float32(blank))
                continue
            size = frame.shape[1::-1]
            foot = pl.project_texture(np.uint8(hard) * 255, q1, size) > 15
            footprints.append(foot)
            ref = pl.project_texture(expected, q1, size)
            semantics = fuse_semantics(
                frame,
                ref,
                foot,
                q1,
                sam[i],
                alternate[i] if alternate else None,
                meta["observations"][i],
                obj["id"],
            )
            alpha = paper_alpha(frame, ref, foot, semantics, q1, obj["id"])
            if label == "green" and not alpha.any() and semantics.any():
                h = ar.marker_matrix(q1) @ np.linalg.inv(ar.marker_matrix(q))
                edge = pl.clipped_paper(frame, semantics, im, sam[s], h, q1)
                if edge is not None:
                    alpha = np.float32(edge) / 255.0
            alphas.append(alpha)
        alphas = temporal_masks(frames, new, footprints, alphas)
        missing = []
        uncertain = []
        residual = [0, 0]
        energy = []
        target_masks = []
        previous_gain = None
        for i, frame in enumerate(frames):
            size = frame.shape[1::-1]
            q0, q1 = orig[i], new[i]
            if q0 is not None:
                mask = pl.footprint(frame, sam[i], q0, obj["id"], None)
                fill = pl.project_texture(olduv, q0, size)
                if label == "green":
                    donor = (
                        (cv.dilate(np.uint8(sam[i]), np.ones((13, 13), np.uint8)) > 0)
                        & ~sam[i]
                        & ar.material_pixels(frame, "green")
                        & ar.material_pixels(fill, "green")
                    )
                    gain = (
                        np.median(
                            frame[donor].astype(float) - fill[donor], axis=0
                        ).clip(-45, 45)
                        if donor.sum() > 30
                        else np.zeros(3)
                    )
                    previous_gain = (
                        gain
                        if previous_gain is None
                        else 0.65 * previous_gain + 0.35 * gain
                    )
                    fill = np.uint8(np.clip(fill.astype(float) + previous_gain, 0, 255))
                    fill, mask = pl.finish_green(frame, fill, mask, q0)
                controls[i][mask > 0] = fill[mask > 0]
            if q1 is None:
                missing.append(i)
                target_masks.append(np.zeros_like(sam[i]))
                continue
            # Geometric paper limits are from the source seed; pose and mask can move independently.
            foot = footprints[i]
            alpha = alphas[i].copy()
            velocity = None if i == 0 or new[i - 1] is None else q1 - new[i - 1]
            fill = stabilized_fill(uv, q1, size, color[i], velocity)
            if label == "green" and alpha.any():
                fill_g, allowed = pl.finish_green(
                    frame,
                    np.uint8(np.clip(fill, 0, 255)),
                    np.uint8(alpha > 0.5) * 255,
                    q1,
                )
                extra = (allowed > 0) & (alpha == 0)
                # Only the measured green material and pale paper extend the seam.
                alpha[extra] = 1.0
                fill = fill_g
            if alpha.any() or (opacities and foot.any()):
                filled = np.uint8(np.clip(fill, 0, 255))
                _, cable, _ = ar.chroma_cable(frame)
                if (cable & (alpha > 0)).any():
                    filled, ok, _ = pl.cable_composite(
                        frame, filled, np.uint8(alpha > 0) * 255
                    )
                    alpha[ok == 0] = 0
                result = frame * (1 - alpha[:, :, None]) + filled * alpha[:, :, None]
                if opacities:
                    result, alpha = static_composite(
                        frame, bg, filled, foot, alpha, opacities[i]
                    )
                edit = alpha > 0
                news[i][edit] = np.uint8(np.clip(result[edit], 0, 255))
                active[i] = np.maximum(active[i], np.uint8(alpha * 255))
            elif (foot & sam[i]).sum() > 24:
                uncertain.append(i)
            target_masks.append(alpha > 0.96)
            raw_score, _ = ar.code_evidence(
                level(frame), q1, obj["id"], ~(sam[i] & foot)
            )
            if raw_score > 0.86:
                for k, result in enumerate((controls[i], news[i])):
                    residual[k] += int(
                        ar.code_evidence(
                            level(result), q1, obj["id"], ~(sam[i] & foot)
                        )[0]
                        > 0.82
                    )
            inside = (
                cv.erode(np.uint8(sam[i] & foot), np.ones((7, 7), np.uint8)) > 0
            ) & (alpha > 0.9)
            if inside.sum() > 100:
                e = []
                for x in (controls[i], news[i]):
                    lum = level(x).astype(np.float32)
                    e.append(
                        float(
                            np.abs(lum - cv.GaussianBlur(lum, (0, 0), 1.8))[
                                inside
                            ].mean()
                        )
                    )
                energy.append(e)
        temporal_color(news, frames, new, target_masks)
        # Evaluate every target in its own surface coordinates.
        rep = dict(
            texture_probes=pseudo,
            id=obj["id"],
            seed=s,
            seed_source=obj.get("origin", "direct"),
            missing_pose=missing,
            rejected_overlap=uncertain,
            residual_code_frames=residual,
            detail_mae_avg=(
                np.mean(energy, axis=0).round(3).tolist() if energy else None
            ),
            **rates(frames, controls, news, sam, new),
        )
        reports.append(rep)
    count = sum(int(np.any(m)) for m in active)
    # Review at the target scale; GPU tracking uses the entire wrist-camera field.
    if label != "rack":
        coords = np.concatenate(
            [
                np.float32(x)
                for row in meta["observations"]
                for k, x in row
                if k == targets[0]["id"]
            ]
            + [np.float32(targets[0]["q"])]
        )
        x0, y0 = np.maximum(coords.min(0).astype(int) - 65, 0)
        x1, y1 = np.minimum(coords.max(0).astype(int) + 65, frames[0].shape[1::-1])
        # Expand to include tracked partials well beyond the directly decoded range.
        for m in active:
            y, x = np.where(m > 24)
            if x.size:
                x0 = min(x0, max(0, int(x.min()) - 24))
                x1 = max(x1, min(m.shape[1], int(x.max()) + 25))
                y0 = min(y0, max(0, int(y.min()) - 24))
                y1 = max(y1, min(m.shape[0], int(y.max()) + 25))
        box = np.s_[y0:y1, x0:x1]
    else:
        box = np.s_[:, :]
    for i in range(n):
        mask = active[i]
        over = frames[i].copy()
        edit = mask > 0
        over[edit] = np.uint8(0.48 * over[edit] + 0.52 * np.float32([42, 202, 111]))
        row = draw_panel(
            [a[box] for a in (frames[i], controls[i], over, news[i])],
            f"{name}   {meta['view']}   source frame {meta['first'] + i}   {meta['pts'][i] * 1e-6:.3f} s",
        )
        video.stdin.write(row.tobytes())
        if i in [0, 16, 32, 48, 64]:
            crops.append(row)
    cv.imwrite(str(output / (name + ".jpg")), np.vstack(crops))
    native_clip(
        output / (name + ".mp4"),
        inputs / (meta["view"] + ".mp4"),
        meta["pts"],
        meta["bounds"],
        news,
        active,
    )
    np.savez_compressed(
        output / (name + "-mask.npz"),
        alpha=np.stack(active),
        bounds=meta["bounds"],
        pts=meta["pts"],
    )
    probes = json.loads(Path(__file__).with_name("probes.json").read_text()).get(
        name, []
    )
    sampled = {}
    for group in ("paper", "preserve"):
        hits = 0
        total = 0
        for check in probes:
            for x, y in check[group]:
                m = active[check["frame"]]
                yy, xx = np.ogrid[: m.shape[0], : m.shape[1]]
                disc = (xx - x) ** 2 + (yy - y) ** 2 <= 4
                hits += int(((m > 25) & disc).sum())
                total += int(disc.sum())
        sampled[group] = {"edited": hits, "total": total}
    return {
        "frames": n,
        "edited_frames": count,
        "targets": reports,
        "sparse_test_probes": sampled,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("split", choices=["development", "held_out"])
    args = p.parse_args()
    cv.setNumThreads(2)
    args.output.mkdir(exist_ok=True, parents=True)
    specs = json.loads(Path(__file__).with_name("evaluation.json").read_text())[
        args.split
    ]
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1840x398",
        "-r",
        "15",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(args.output / (args.split + ".mp4")),
    ]
    report = {}
    with subprocess.Popen(command, stdin=subprocess.PIPE) as enc:
        for spec in specs:
            report[spec["name"]] = process(
                args.work / spec["name"], args.inputs, args.output, enc
            )
            print(spec["name"], json.dumps(report[spec["name"]]), flush=True)
        enc.stdin.close()
        assert enc.wait() == 0
    (args.output / (args.split + ".json")).write_text(json.dumps(report, indent=2))
