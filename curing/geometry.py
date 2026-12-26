"""Targets in mm, x along columns. The geometry definition uses no dose fields."""

from pathlib import Path
import numpy as np
import json

D = Path(__file__).resolve().parent
q = (np.arange(1000) + 0.5) * 0.01


def diamond(k):
    a = 2 * np.pi * q / 3
    s, c = np.sin(a), np.cos(a)
    z = 2 * np.pi * (k + 0.5) / 60
    return np.abs(
        (s[:, None] * s[None, :] + c[:, None] * c[None, :]) * np.sin(z)
        + (s[:, None] * c[None, :] + c[:, None] * s[None, :]) * np.cos(z)
    ).astype("f")


def sweep(last=2.20):
    # Nearest projection onto each straight segment and each semicircular return.
    y, x = np.meshgrid(q, q, indexing="ij")
    track = np.zeros_like(x)
    dist = np.full_like(x, 100.0)
    length = 0.0

    def add(d, u, L):
        nonlocal length
        take = d < dist
        track[take] = length + u[take]
        dist[take] = d[take]
        length += L

    ys = [0.80, 2.25, 4.15, 6.45, 9.00]
    ends = [0.0, 8.6, 1.5, 8.35, last, 10.0]
    for i, h in enumerate(ys):
        a, b = ends[i : i + 2]
        direction = np.sign(b - a)
        L = abs(b - a)
        u = np.clip((x - a) * direction, 0, L)
        add(np.hypot(x - a - direction * u, y - h), u, L)
        if i == 4:
            break
        r = (ys[i + 1] - h) * 0.5
        dy = y - h - r
        dx = (x - b) * direction
        u = np.arctan2(dx, -dy)
        mask = dx >= 0
        add(np.where(mask, abs(np.hypot(dx, dy) - r), np.inf), u * r, np.pi * r)
    t = track / length
    width = np.interp(
        t,
        [0.0, 0.09, 0.18, 0.28, 0.41, 0.51, 0.59, 0.71, 0.8, 0.90, 1.0],
        [0.80, 0.80, 0.36, 0.68, 0.54, 0.30, 0.72, 0.44, 0.84, 0.38, 0.70],
    )
    z = 0.55 + 4.90 * t
    return dist, width, z, length


from functools import lru_cache

axis = lru_cache(maxsize=1)(sweep)


def target(name, k):
    if name == "gyroid":
        from .replay import slice_target

        return slice_target(k)
    if name == "diamond":
        return diamond(k) < 0.36619263887405396
    assert name == "channel2"
    d, w, z, _ = axis()
    return (2 * d / w) ** 2 + (((k + 0.5) * 0.05 - z) / 0.46) ** 2 >= 1
