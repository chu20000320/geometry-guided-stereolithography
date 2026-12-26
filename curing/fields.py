"""Lossless field reader and checks against the single-line measurements."""

from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy.ndimage import binary_fill_holes, label


def samples(shard):
    """Yield zero-based sample index, dose, binary mask. Each digest covers both arrays."""
    with np.load(shard, allow_pickle=False) as f:
        columns, lookup, bits, digests = (
            f[k] for k in ("columns", "column_map", "mask_bits", "sha256")
        )
        ids = f["index"]
    assert len(ids) == 2000
    for i, idx in enumerate(ids):
        d = np.take(columns[i], lookup[i], axis=1).astype("<f4", copy=False)
        m = np.unpackbits(bits[i]).reshape(200, 300)
        assert d.shape == m.shape and np.isfinite(d).all()
        h = hashlib.sha256(d.tobytes())
        h.update(m.tobytes())
        if h.digest() != digests[i].tobytes():
            raise ValueError(f"Mismatched sample {idx}")
        yield int(idx), d, m


def geometry(dose):
    mask = binary_fill_holes(dose >= 1)
    components, count = label(mask)
    if count > 1:
        mask = components == (1 + np.argmax(np.bincount(components.ravel())[1:]))
    return mask


def verify(data, root, result):
    df = pd.read_csv(root / "SI/02_single_line_index.csv").sort_values("sample_id")
    strict = pd.read_csv(root / "F4/strict_predictions.csv")
    ids = {j: k for k, j in enumerate(strict.source.values[::4])}
    assert len(ids) == 512
    derived = np.empty((2048, 7500), dtype="u1")
    table = np.load(root / "F4/tables.npz")
    assert np.array_equal(table["ids"][-2048:], strict.target)
    dimensions = df[["depth_um", "width_um"]].values
    energy = df.laser_power.to_numpy()
    observed = np.empty_like(dimensions)
    count = 0
    for start in range(0, 100000, 2000):
        path = data / f"SLA_{start:06d}_{start + 1999:06d}.npz"
        for idx, d, m in samples(path):
            assert idx == count
            count += 1
            observed[idx] = 2 * m.any(1).sum(), 2 * m.sum(1).max()
            if idx in ids:
                for j, power in enumerate([60, 80, 100, 120]):
                    derived[4 * ids[idx] + j] = np.packbits(geometry(d * (power / energy[idx])))
            if idx == 88630:
                example = np.load(root / "F3/field_contour.npz")
                np.testing.assert_array_equal(example["dose"], d)
                np.testing.assert_array_equal(example["mask"], m)
            if idx == 32989:
                example = np.load(root / "F4/example.npz")
                target = example["target_dose"]
                np.testing.assert_allclose(target, d * (target.max() / d.max()), rtol=1e-5)
                np.testing.assert_allclose(example["companion_dose"], 2 * target)
        print("Verified records", count, flush=True)
    np.testing.assert_array_equal(observed, dimensions)
    np.testing.assert_array_equal(
        np.unpackbits(derived, axis=1).reshape(-1, 200, 300).sum(2), table["raw_w"][-2048:]
    )
    import zipfile

    with zipfile.ZipFile(data / "Training_features.zip") as z, z.open("training/strict/bits.npy") as f:
        np.testing.assert_array_equal(derived, np.load(f))
    np.save(result / "strict_masks.npy", derived)
    return dict(
        verified=count,
        strict_masks=len(derived),
        matched_dimensions=int((observed == dimensions).sum()),
    )
