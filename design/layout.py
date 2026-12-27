"""Repeat one independently optimized layout. Layer numbers are one-based."""

import argparse
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import numpy as np
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tempfile, json, hashlib
from core_data import assemble
import importlib.metadata

sys.modules.setdefault("importlib_metadata", importlib.metadata)
from tpms_static_core import Config, counts
from tpms_block_moves import optimize_block_layer
from curing.geometry import target


def optimize(data, name, arm, layer):
    k = layer - 1
    cfg = Config()
    cfg.check()
    name5 = "D5_design.zip"
    record = json.loads((Path(__file__).resolve().parents[1] / "core_files.json").read_text())[
        name5
    ]
    with tempfile.TemporaryDirectory() as tmp:
        archive = assemble(data, Path(tmp), name5, record)
        assert hashlib.sha256(archive.read_bytes()).hexdigest() == record["sha256"]
        with ZipFile(archive) as z:
            bank = np.load(BytesIO(z.read("source/D5_%s_kernels.npz" % name)))["design_kernels"]
            stored = np.load(BytesIO(z.read("source/D5_%s_sites.npz" % name)))
        a, b = stored["offsets"][k : k + 2]
        expected = stored[arm][a:b]
    t = target(name, k)
    palette = {"S01": [0], "pair": [0, 4], "full": list(range(16))}[arm]
    trials = []
    for start, offset in [(4 if arm == "full" else len(palette) - 1, 4000), (0, 0)]:
        try:
            dose, a, info = optimize_block_layer(
                t,
                cfg,
                bank[palette],
                start,
                int(t.sum() * 0.0015),
                1000,
                20261022 + k + offset,
            )
        except ValueError as err:
            if "uniform start exceeds" not in str(err):
                raise
            continue
        trials.append((*counts(dose, t), np.array(palette + [-1], np.int8)[a]))
    over, under, choice = min(trials, key=lambda x: x[:2])
    np.testing.assert_array_equal(expected, choice)
    print(name, arm, layer, "matched", len(choice), "sites", over, under)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--geometry", choices=["gyroid", "diamond", "channel2"], default="gyroid")
    p.add_argument("--arm", choices=["S01", "pair", "full"], default="full")
    p.add_argument("--layer", type=int, default=8)
    a = p.parse_args()
    if not 1 <= a.layer <= 120:
        p.error("Layer must be in 1..120")
    optimize(a.data, a.geometry, a.arm, a.layer)
