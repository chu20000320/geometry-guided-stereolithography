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
