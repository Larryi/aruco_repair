"""Verify the full playback clock and scan repaired pixels for surviving complete codes."""

import json
from pathlib import Path
import av
import cv2 as cv
from appearance import rg


def audit(source, final, every, report):
    detector = rg.make_detector()
    found = []
    n = 0
    tested = 0
    with av.open(str(source)) as left, av.open(str(final)) as right:
        a = left.streams.video[0]
        b = right.streams.video[0]
        if (a.width, a.height) != (b.width, b.height):
            raise ValueError("Resolution mismatch")
        a.codec_context.thread_count = 3
        b.codec_context.thread_count = 3
        for i, (f, g) in enumerate(zip(left.decode(a), right.decode(b), strict=True)):
            if (f.pts * f.time_base, f.duration * f.time_base) != (
                g.pts * g.time_base,
                g.duration * g.time_base,
            ):
                raise ValueError(f"Timing at {i}")
            n += 1
            if i % every:
                continue
            tested += 1
            gray = g.to_ndarray(format="gray")
            for mid, q in rg.find_tags(gray, detector, set(range(50)), variants=False):
                yes, c = rg.cell_agreement(gray, q, mid)
                if yes and c >= 30:
                    found.append(
                        dict(frame=i, id=int(mid), corners=q.round(1).tolist())
                    )
        record = dict(
            frames=n,
            pts_and_duration_matched=n,
            width=a.width,
            height=a.height,
            duration=float(a.duration * a.time_base),
            scan_stride=every,
            scan_samples=tested,
            decoded_candidates=found,
        )
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(record, indent=2))
    print(source.name, n, tested, "decoded", len(found), flush=True)


if __name__ == "__main__":
    import sys

    cv.setNumThreads(2)
    audit(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]))
