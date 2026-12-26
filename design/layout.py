"""Repeat one independently optimized layout. Layer numbers are one-based."""

import argparse
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import redesign as r
from curing.geometry import target


def optimize(data, name, arm, layer):
    k = layer - 1
    cfg = r.Config()
    cfg.check()
    with ZipFile(data / "D5_design.zip") as z:
        bank = r.kernels(BytesIO(z.read("source/D5_design_radial.npz")))
        stored = np.load(BytesIO(z.read("layouts/%s/L%03d.npz" % (name, layer))))
    t = target(name, k)
    palette = {"S05": [4], "pair": [0, 4], "all": list(range(16))}[arm]
    trials = []
    for start, offset in zip(([4, 4] if arm == "S05" else [4, 0]), [4000, 0]):
        try:
            _, a, info = r.optimize_block_layer(
                t,
                cfg,
                bank[palette],
                palette.index(start),
                int(t.sum() * 0.0015),
                1000,
                20261022 + k + offset,
            )
        except ValueError as err:
            if "uniform start exceeds" not in str(err):
                raise
            continue
        trials.append(
            (info["final_over"], info["final_under"], np.array(palette + [-1], np.int8)[a])
        )
    over, under, choice = min(trials, key=lambda x: x[:2])
    np.testing.assert_array_equal(stored[arm], choice)
    print(name, arm, layer, "matched", len(choice), "sites", over, under)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--geometry", choices=["gyroid", "diamond", "channel2"], default="gyroid")
    p.add_argument("--arm", choices=["S05", "pair", "all"], default="all")
    p.add_argument("--layer", type=int, default=8)
    a = p.parse_args()
    if not 1 <= a.layer <= 120:
        p.error("Layer must be in 1..120")
    optimize(a.data, a.geometry, a.arm, a.layer)

