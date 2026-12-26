"""Optional regeneration of the optimized site assignments using the frozen kernels."""

from pathlib import Path
import argparse, sys, zipfile, io
import numpy as np

if sys.version_info < (3, 9):
    import importlib.metadata

    sys.modules.setdefault("importlib_metadata", importlib.metadata)
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tpms_static_core import Config, layer_target, lattice_sites
from tpms_block_moves import optimize_block_layer
from curing.replay import kernels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--layer", type=int, choices=range(1, 121), metavar="1..120", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    cfg = Config()
    k = args.layer - 1
    with zipfile.ZipFile(args.data / "D5_design.zip") as z:
        bank = kernels(io.BytesIO(z.read("F5/design_optimization_radial.npz")))
        reference = np.load(io.BytesIO(z.read(f"F5/grids/L{k + 1:03d}.npz")))
    target = layer_target(cfg, k)
    sites = lattice_sites(target, cfg)
    choices = []
    for start in (4, 0):
        try:
            _, assignment, info = optimize_block_layer(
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
    if not choices:
        raise ValueError("No feasible assignment")
    over, under, selected = min(choices, key=lambda x: x[:2])
    with args.out.open("xb") as f:
        np.savez_compressed(f, sites_yx=sites, assignment=selected)
    print(
        "Changed assignments",
        np.count_nonzero(selected != reference["assignment"]),
        "over",
        over,
        "under",
        under,
    )


if __name__ == "__main__":
    main()
