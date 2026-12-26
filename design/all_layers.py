"""Repeat site selection on all target layers and compare every printing assignment."""

import os, sys, io, zipfile, argparse, csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, str(Path(__file__).resolve().parent))
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import redesign as r
import numpy as np


def solve(args):
    data, k = args
    cfg = r.Config()
    with zipfile.ZipFile(data / "D5_design.zip") as z:
        bank = r.kernels(io.BytesIO(z.read("F5/design_optimization_radial.npz")))
        reference = np.load(io.BytesIO(z.read(f"F5/grids/L{k + 1:03d}.npz")))
    target = r.layer_target(cfg, k)
    sites = r.lattice_sites(target, cfg)
    np.testing.assert_array_equal(sites, reference["sites_yx"])
    choices = []
    for start in (4, 0):
        try:
            _, assignment, info = r.optimize_block_layer(
                target,
                cfg,
                bank,
                start,
                int(target.sum() * cfg.under_limit),
                1000,
                20261022 + k + start * 1000,
            )
        except ValueError:
            continue
        choices.append((info["final_over"], info["final_under"], assignment))
    over, under, selected = min(choices, key=lambda x: x[:2])
    return [
        k + 1,
        len(sites),
        int((selected >= 0).sum()),
        over,
        under,
        np.count_nonzero(selected != reference["assignment"]),
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    with args.out.open("x", newline="") as fp, ProcessPoolExecutor(args.workers) as pool:
        writer = csv.writer(fp)
        writer.writerow(["layer", "sites", "retained", "over", "under", "changed"])
        changed = 0
        for row in pool.map(solve, [(args.data, k) for k in range(120)]):
            changed += row[-1]
            writer.writerow(row)
            fp.flush()
            if row[0] % 20 == 0:
                print(row[0], "layers", changed, "changed", flush=True)
    assert changed == 0, changed
