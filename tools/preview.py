#!/usr/bin/env python3
"""Render quick-look images of a map: top-down and side views (RGB, z-buffered).

    python tools/preview.py MAP.las OUT_PREFIX [--res 0.02] [--max-points 20000000]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openlixel.util import read_las  # noqa: E402


def render(xyz, rgb, axes, depth_axis, res, flip_depth=False):
    import cv2
    uv = xyz[:, axes]
    lo = uv.min(0)
    ij = np.floor((uv - lo) / res).astype(np.int64)
    W, H = ij.max(0) + 1
    d = xyz[:, depth_axis] * (-1 if flip_depth else 1)
    order = np.argsort(d)                      # nearest last -> wins
    img = np.zeros((H, W, 3), np.uint8)
    img[H - 1 - ij[order, 1], ij[order, 0]] = rgb[order]
    img = cv2.dilate(img, np.ones((2, 2), np.uint8))
    s = min(1.0, 2400 / max(H, W))
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def main():
    import cv2
    ap = argparse.ArgumentParser()
    ap.add_argument("las")
    ap.add_argument("out")
    ap.add_argument("--res", type=float, default=0.02)
    ap.add_argument("--max-points", type=int, default=20_000_000)
    ap.add_argument("--cut", type=float, default=2.5, help="top view: keep points below ground + cut (m)")
    a = ap.parse_args()
    d = read_las(a.las)
    xyz = d["xyz"]
    rgb = d.get("rgb")
    if rgb is None:
        g = np.clip(d.get("intensity", np.full(len(xyz), 128)).astype(float) * 2, 0, 255).astype(np.uint8)
        rgb = np.c_[g, g, g]
    cls = d.get("cls")
    if len(xyz) > a.max_points:
        k = np.random.default_rng(0).choice(len(xyz), a.max_points, replace=False)
        xyz, rgb = xyz[k], rgb[k]
        cls = cls[k] if cls is not None else None
    # crop to where the bulk of the points are (sparse far returns through windows etc.)
    lo, hi = np.percentile(xyz[:, :2], 1, axis=0) - 1.0, np.percentile(xyz[:, :2], 99, axis=0) + 1.0
    keep = np.all((xyz[:, :2] >= lo) & (xyz[:, :2] <= hi), axis=1)
    xyz, rgb = xyz[keep], rgb[keep]
    cls = cls[keep] if cls is not None else None
    # top view: cut away the roof so the floor plan is visible. With ground classes, cut at
    # 2.5 m above the ground; otherwise just below the highest 3% of points.
    if cls is not None and (cls == 2).sum() > 1000:
        m = xyz[:, 2] < np.median(xyz[cls == 2, 2]) + a.cut
    else:
        m = xyz[:, 2] < np.percentile(xyz[:, 2], 97) - 0.3
    cv2.imwrite(a.out + "_top.jpg", render(xyz[m], rgb[m], [0, 1], 2, a.res)[:, :, ::-1])
    cv2.imwrite(a.out + "_side.jpg", render(xyz, rgb, [0, 2], 1, a.res, flip_depth=True)[:, :, ::-1])
    print("wrote", a.out + "_top.jpg", a.out + "_side.jpg")


if __name__ == "__main__":
    main()
