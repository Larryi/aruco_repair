"""Find an image-space seed on a cropped sticker using verified views elsewhere."""

import cv2 as cv
import numpy as np


def descriptors(extractor, image, mask=None):
    kp, desc = extractor.detectAndCompute(cv.cvtColor(image, cv.COLOR_BGR2GRAY), mask)
    return np.float32([k.pt for k in kp]), desc


def retrieve(frames, library, mid, ar, rg, material):
    sift = cv.SIFT_create(nfeatures=1100, contrastThreshold=0.012)
    matcher = cv.BFMatcher(cv.NORM_L2)
    refs = []
    for image, q in library:
        coverage = rg.outline(image.shape[:2], [ar.extent_polygon(q, [0.65] * 4)])
        xy, d = descriptors(sift, image, coverage)
        if d is not None and len(d) >= 8:
            refs.append((xy, d, q))
    found = []
    for i in range(0, len(frames), 5):
        frame = frames[i]
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        xy, d = descriptors(sift, frame)
        if d is None or len(d) < 8:
            continue
        for base, desc, q in refs:
            matches = [
                pair[0]
                for pair in matcher.knnMatch(desc, d, k=2)
                if len(pair) == 2 and pair[0].distance < 0.77 * pair[1].distance
            ]
            if len(matches) < 8:
                continue
            src = np.float32([base[m.queryIdx] for m in matches])
            dst = np.float32([xy[m.trainIdx] for m in matches])
            h, valid = cv.findHomography(src, dst, cv.RANSAC, 2.2, maxIters=1500)
            if h is None or valid.sum() < 8:
                continue
            pos = rg.project(h, q)
            if (
                not np.isfinite(pos).all()
                or not cv.isContourConvex(pos)
                or abs(cv.contourArea(pos)) < 500
            ):
                continue
            score, _ = ar.code_evidence(gray, pos, mid)
            if score < 0.88 or not rg.cell_agreement(gray, pos, mid)[0]:
                continue
            green = bool(ar.green_collar(frame, pos))
            if material == "green" and not green:
                continue
            found.append((i, pos, float(score + min(valid.sum(), 40) * 0.015), green))
            break
    if found:
        return {"id": mid, "observations": found, "origin": "retrieved"}
