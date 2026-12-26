"""Generate 120 slices for each geometry and replay all eight arms per slice."""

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


def init_worker(root, name):
    global layout, geom, banks, lut, design
    geom = name
    layout = root / "layouts" / geom
    stage = root / "source/D6_raw/stage2" / geom
    ref = kernels(root / "F5/design_verification_radial.npz")
    design = kernels(root / "source/D5_design_radial.npz")
    if name == "gyroid":
        ix = read(root / "F5/sealed_map.json")["opaque_response_to_source_group"]
    else:
        ix = read(layout / "mapping.json")["original_indices"]
    lut = {}
    banks = dict.fromkeys(["uniform", "S05", "pair", "all"], ref)
    for i, c in enumerate(read(stage / "search.json")["candidates"], 1):
        key = "rank" + str(i)
        banks[key] = kernels(stage / ("rank%d.npz" % i))
        a = np.full(17, -1, dtype=np.int8)
        a[ix] = c["groups"]
        lut[key] = a


def run_layer(k):
    t = target(geom, k)
    s = (np.argwhere(t[2::5, 2::5]) * 5 + 2).astype(np.int32)
    masks = {"target": np.packbits(t, axis=1)}
    with np.load(layout / ("L%03d.npz" % (k + 1))) as f:
        plan = {"uniform": np.full(len(s), 4, dtype=np.int8)}
        for a in ("S05", "pair", "all"):
            plan[a] = f[a]
            assert len(s) == len(f[a]) and f[a + "_counts"][1] <= 0.0015 * t.sum()
            y = scatter(s, plan[a], design) >= 1
            assert (~y & t).sum() <= 0.0015 * t.sum()
            np.testing.assert_allclose([(y & ~t).sum(), (~y & t).sum()], f[a + "_counts"], atol=2)
    for a, lookup in lut.items():
        plan[a] = lookup[plan["all"]]
        assert np.array_equal(plan[a] >= 0, plan["all"] >= 0)
    rows = []
    for a, g in plan.items():
        y = expose(s, g, banks[a], k == (7 if geom == "gyroid" else 58))
        rows.append([geom, a, k + 1, t.sum(), (y & ~t).sum(), (~y & t).sum(), (g >= 0).sum()])
        if a == "uniform" or a in lut:
            masks[a.replace("rank", "r")] = np.packbits(y, axis=1)
    return rows, masks


def verify(root, result):
    src = root / "source"
    summary = pd.read_csv(src / "D6_cross_summary.csv")
    reference = pd.read_csv(src / "D6_layers.csv")
    rows = []
    for name in ("gyroid", "diamond", "channel2"):
        print("Replaying", name, flush=True)
        with np.load(src / "D6_raw" / (name + "_volumes.npz")) as a:
            volumes = dict(a)
        workers = int(os.environ.get("REPLAY_WORKERS", "3"))
        with ProcessPoolExecutor(workers, initializer=init_worker, initargs=(root, name)) as pool:
            for k, (layer, masks) in enumerate(pool.map(run_layer, range(120))):
                for code, m in masks.items():
                    assert np.array_equal(m, volumes[code][k]), (name, code, k)
                rows.extend(layer)
                if k % 20 == 19:
                    print(name, k + 1, flush=True)
    df = pd.DataFrame(
        rows, columns=["geometry", "arm", "layer", "target", "over", "under", "retained"]
    )
    df.to_csv(result / "recomputed_layers.csv", index=False)
    for row in summary.itertuples():
        block = df[(df.geometry == row.geometry) & (df.arm == row.arm)]
        assert len(block) == 120
        ratios = 100 * block[["over", "under"]].sum().values / block.target.sum()
        np.testing.assert_allclose(ratios, [row.over_pct, row.under_pct], atol=1e-10)
        if row.arm.startswith("rank"):
            ref = reference[
                (reference.geometry == row.geometry) & (reference["rank"] == int(row.arm[-1]))
            ]
            keys = ["layer", "target", "over", "under", "retained"]
            np.testing.assert_array_equal(block[keys], ref.sort_values("layer")[keys])
    return dict(layers=len(df), candidate_layers=len(reference), verified_layouts=9)
