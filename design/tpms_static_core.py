from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy import ndimage as ndi
from scipy.signal import fftconvolve


@dataclass(frozen=True)
class Config:
    size_um: float = 10000.0
    height_um: float = 6000.0
    layer_um: float = 50.0
    pixel_um: float = 10.0
    pitch_um: float = 50.0
    period_um: float = 3000.0
    level: float = 0.4623341606609397
    under_limit: float = 0.0015
    interaction_radius_um: float = 125.0

    def check(self) -> None:
        for name in ("size_um", "height_um", "layer_um", "pixel_um", "pitch_um"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name, ratio in (
            ("size/pixel", self.size_um / self.pixel_um),
            ("height/layer", self.height_um / self.layer_um),
            ("pitch/pixel", self.pitch_um / self.pixel_um),
        ):
            if not np.isclose(ratio, round(ratio)):
                raise ValueError(f"{name} must be integral: {ratio}")
        if not 0 <= self.under_limit < 1:
            raise ValueError("under_limit must lie in [0,1)")


def layer_target(cfg: Config, k: int) -> np.ndarray:
    """Slice the analytic geometry used to construct gyroid_tpms_v3.stl.

    The STL is a smoothed 30 um mesh approximation of this implicit surface;
    this function is explicitly a design-geometry slice, not an STL raster.
    """
    n = round(cfg.size_um / cfg.pixel_um)
    xy = (np.arange(n, dtype=np.float32) + 0.5) * cfg.pixel_um
    z = (k + 0.5) * cfg.layer_um
    a = 2.0 * np.pi * xy / cfg.period_um
    cz, sz = np.cos(2.0 * np.pi * z / cfg.period_um), np.sin(2.0 * np.pi * z / cfg.period_um)
    # Array axes are (y, x), matching build_tpms_v3.gyroid_solid.
    f = np.cos(a)[:, None] * np.sin(a)[None, :] + np.sin(a)[:, None] * cz + sz * np.cos(a)[None, :]
    return np.abs(f) < cfg.level


def lattice_sites(target: np.ndarray, cfg: Config) -> np.ndarray:
    step = round(cfg.pitch_um / cfg.pixel_um)
    idx = np.arange(step // 2, target.shape[0], step)
    yy, xx = np.meshgrid(idx, idx, indexing="ij")
    xy = np.stack((yy[target[yy, xx]], xx[target[yy, xx]]), axis=1)
    return xy.astype(np.int32)


def field_kernel(u: np.ndarray, r_um: np.ndarray, surf: float, cfg: Config) -> np.ndarray:
    radius_px = int(np.ceil(cfg.interaction_radius_um / cfg.pixel_um))
    offsets = np.arange(-radius_px, radius_px + 1) * cfg.pixel_um
    yy, xx = np.meshgrid(offsets, offsets, indexing="ij")
    kernel = np.interp(np.hypot(xx, yy), r_um, u[0], left=u[0, 0], right=0.0)
    return np.asarray(kernel * surf, dtype=np.float32)


def full_dose(shape: tuple[int, int], sites: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    impulses = np.zeros(shape, np.float32)
    if len(sites):
        impulses[sites[:, 0], sites[:, 1]] = 1.0
    return fftconvolve(impulses, kernel, mode="same").astype(np.float32)


@njit(cache=True)
def deletion_effect(dose, target, kernel, cy, cx):
    r = kernel.shape[0] // 2
    over_saved = 0
    under_added = 0
    exterior_energy = 0.0
    for dy in range(-r, r + 1):
        y = cy + dy
        if y < 0 or y >= dose.shape[0]:
            continue
        for dx in range(-r, r + 1):
            x = cx + dx
            if x < 0 or x >= dose.shape[1]:
                continue
            v = kernel[dy + r, dx + r]
            old = dose[y, x]
            if not target[y, x] and old >= 1.0:
                exterior_energy += v
            if old >= 1.0 and old - v < 1.0:
                if target[y, x]:
                    under_added += 1
                else:
                    over_saved += 1
    return over_saved, under_added, exterior_energy


@njit(cache=True)
def subtract_site(dose, kernel, cy, cx):
    r = kernel.shape[0] // 2
    for dy in range(-r, r + 1):
        y = cy + dy
        if y < 0 or y >= dose.shape[0]:
            continue
        for dx in range(-r, r + 1):
            x = cx + dx
            if 0 <= x < dose.shape[1]:
                dose[y, x] -= kernel[dy + r, dx + r]


def counts(dose: np.ndarray, target: np.ndarray) -> tuple[int, int]:
    cured = dose >= 1.0
    return int(np.count_nonzero(cured & ~target)), int(np.count_nonzero(~cured & target))


def optimize_layer(
    target: np.ndarray,
    sites: np.ndarray,
    kernel: np.ndarray,
    max_under: int,
    initial_dose: np.ndarray | None = None,
):
    """A monotone edge-first deletion heuristic, restarting from all sites.

    The exact under count is checked after every deletion. A deletion with no
    immediate cured-pixel benefit is allowed because several overlapping
    sites can each have to be removed before an exterior pixel falls below 1.
    """
    dose = (
        initial_dose.copy() if initial_dose is not None else full_dose(target.shape, sites, kernel)
    )
    base_over, base_under = counts(dose, target)
    kept = np.ones(len(sites), dtype=bool)
    if base_under > max_under:
        return dose, kept, (base_over, base_under), (base_over, base_under), False
    distance = ndi.distance_transform_edt(target)
    radius = kernel.shape[0] // 2
    eligible = np.flatnonzero(distance[sites[:, 0], sites[:, 1]] <= radius + 1)
    order = eligible[np.argsort(distance[sites[eligible, 0], sites[eligible, 1]], kind="stable")]
    current_under = base_under
    for idx in order:
        cy, cx = map(int, sites[idx])
        saved, added, energy = deletion_effect(dose, target, kernel, cy, cx)
        if energy <= 1e-8 or current_under + added > max_under:
            continue
        subtract_site(dose, kernel, cy, cx)
        kept[idx] = False
        current_under += added
    after = counts(dose, target)
    if after[1] > max_under:
        raise AssertionError("under-cure budget exceeded")
    if after[0] > base_over:
        raise AssertionError("deleting sites increased over-cure")
    return dose, kept, (base_over, base_under), after, True
