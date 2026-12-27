"""Generate 120 slices for each geometry and replay seven assignments per slice."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.signal import fftconvolve


def slice_target(layer):
    a = 2 * np.pi * ((np.arange(1000, dtype=np.float32) + 0.5) * 10.0) / 3000.0
    z = 2 * np.pi * ((layer + 0.5) * 50.0) / 3000.0
    f = (
        np.cos(a)[:, None] * np.sin(a)[None, :]
        + np.sin(a)[:, None] * np.cos(z)
        + np.sin(z) * np.cos(a)[None, :]
    )
    return np.abs(f) < 0.4623341606609397


def kernels(path):
    pos = np.arange(-13, 14) * 10.0
    radius = np.hypot(pos[:, None], pos)
    with np.load(path) as data:
        r, u = data["r_um"], data["normalized_radial_u"]
    return np.array(
        [
            np.interp(radius, r, u[g % 4, 0], right=0.0) * (2.948 * (60 + 20 * (g // 4)) / 60)
            for g in range(16)
        ],
        dtype=np.float32,
    )


def accumulate(sites, assignments, bank, check=False):
    # Each site lies on the five-pixel lattice.
    lattice = np.full((200, 200), 16, dtype="i4")
    valid = assignments >= 0
    lattice[tuple((sites[valid] // 5).T)] = assignments[valid]
    bank = np.concatenate([bank, np.zeros((1, 27, 27), dtype=np.float32)])
    v = np.zeros((1026, 1026), dtype=np.float64)
    # Sum by site in double precision and resolve near-threshold events with the original FFT.
    for y, x in sites[valid]:
        v[y : y + 27, x : x + 27] += bank[lattice[y // 5, x // 5]]
    dose = v[13:-13, 13:-13]
    if check or np.any(abs(dose - 1) < 1e-4):
        exact = np.zeros(dose.shape, dtype="f")
        for group in np.unique(assignments[valid]):
            spikes = np.zeros_like(exact)
            spikes[tuple(sites[assignments == group].T)] = 1
            exact += fftconvolve(spikes, bank[group], mode="same")
        assert np.max(abs(dose - exact)) < 1e-4
        dose = exact
    return dose


from .geometry import target
from concurrent.futures import ProcessPoolExecutor
import importlib.metadata, sys, os

sys.modules.setdefault("importlib_metadata", importlib.metadata)
from numba import njit


@njit
def scatter(sites, assignments, bank):
    dose = np.zeros((1026, 1026), np.float64)
    for i in range(len(sites)):
        g = assignments[i]
        if g < 0:
            continue
        y, x = sites[i]
        for row in range(27):
            for col in range(27):
                dose[y + row, x + col] += bank[g, row, col]
    return dose[13:-13, 13:-13].copy()


def expose(sites, groups, bank, force):
    dose = scatter(sites, groups, bank)
    if force or np.any(abs(dose - 1) < 1.0e-4):
        exact = np.zeros(dose.shape, np.float32)
        for g in np.unique(groups[groups >= 0]):
            spikes = np.zeros_like(exact)
            spikes[tuple(sites[groups == g].T)] = 1
            exact += fftconvolve(spikes, bank[g], mode="same")
        assert np.max(abs(dose - exact)) < 1.0e-4
        dose = exact
    return dose >= 1


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def verify(root, result):
    """Replay each final layout and each retained candidate from the recorded sites."""
    s = root / "source"
    design = pd.read_csv(s / "D5_layers.csv").set_index(["geometry", "layer", "arm"])
    candidates = pd.read_csv(s / "D6_candidate_layers.csv").set_index(["geometry", "layer", "rank"])
    choice = read(result / "selection.json")
    rows = []
    for geom in ("gyroid", "diamond", "channel2"):
        print("Replaying", geom, flush=True)
        stage = s / "D6_raw" / geom
        volume = np.load(s / "D6_raw" / (geom + "_volumes.npz"))
        masks = {k: volume[k] for k in volume.files}
        source = np.load(s / ("D5_" + geom + "_sites.npz"))
        layout = {k: source[k] for k in source.files}
        groups = np.load(s / ("D5_" + geom + "_kernels.npz"))
        banks = {r: kernels(stage / ("rank%d.npz" % r)) for r in range(1, 5)}
        best = choice[geom]["rank"]
        np.testing.assert_array_equal(banks[best], groups["replay_kernels"])
        lookup = {}
        for rank, item in enumerate(read(result / (geom + "_search.json"))["candidates"], 1):
            lut = np.full(17, -1, dtype=np.int8)
            lut[groups["group"] - 1] = item["groups"]
            lookup[rank] = lut
        for k in range(120):
            truth = target(geom, k)
            np.testing.assert_array_equal(np.packbits(truth, axis=1), masks["target"][k])
            a, b = layout["offsets"][k : k + 2]
            sites = layout["yx"][a:b]
            np.testing.assert_array_equal(np.argwhere(truth[2::5, 2::5]) * 5 + 2, sites)
            plans = {key: layout[key][a:b] for key in ["S01", "pair", "full"]}
            plans["uniform"] = np.full(len(sites), 4, dtype=np.int8)
            assert np.isin(plans["S01"], [-1, 0]).all() and np.isin(plans["pair"], [-1, 0, 4]).all()
            for arm, y in plans.items():
                ref = design.loc[(geom, k + 1, arm)]
                active = y >= 0
                assert active.sum() == ref.sites and truth.sum() == ref.area
                if arm != "uniform":
                    assert ref.design_under <= int(ref.area * 0.0015)
                if arm == "full":
                    np.testing.assert_array_equal(lookup[best][y], y)
                for rank in range(1, 5) if arm == "full" else [best]:
                    assigned = lookup[rank][y] if arm == "full" else y
                    assert (assigned[active] >= 0).all()
                    solid = expose(sites[active], assigned[active], banks[rank], False)
                    key = arm if rank == best else "rank%d" % rank
                    np.testing.assert_array_equal(np.packbits(solid, axis=1), masks[key][k])
                    over, under = int((solid & ~truth).sum()), int((truth & ~solid).sum())
                    if rank == best:
                        assert (over, under) == (ref.over, ref.under)
                    if arm == "full":
                        ref2 = candidates.loc[(geom, k + 1, rank)]
                        assert (over, under) == (ref2.over, ref2.under)
                    rows.append(
                        [geom, k + 1, key, rank, int(truth.sum()), over, under, int(active.sum())]
                    )
    df = pd.DataFrame(rows, columns="geometry layer arm rank area over under sites".split())
    df.to_csv(result / "recomputed_layers.csv", index=False)
    totals = df.groupby(["geometry", "arm"])[["area", "over", "under", "sites"]].sum()
    for metric in ["over", "under"]:
        totals[metric + "_pct"] = 100 * totals[metric] / totals.area
    totals.to_csv(result / "replay_totals.csv")
    return dict(layers=len(df), parts=3, layouts=12, candidates=12)
