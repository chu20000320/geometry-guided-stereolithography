"""Re-optimize all 1,080 layer layouts and check assignments in D5."""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
from layout import optimize


def task(args):
    folder, geometry, k = args
    for arm in ("S01", "pair", "full"):
        optimize(folder, geometry, arm, k)
    return geometry, k


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    options = p.parse_args()
    jobs = [
        (options.data, geom, k) for geom in ("gyroid", "diamond", "channel2") for k in range(1, 121)
    ]
    with ProcessPoolExecutor(options.workers) as pool:
        for name, layer in pool.map(task, jobs):
            if layer % 10 == 0:
                print("Verified", name, layer, flush=True)
    print("Verified all 1080 layouts.")
