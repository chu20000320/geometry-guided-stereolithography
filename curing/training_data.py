"""Read training examples. Validation and test rows must never have teacher targets."""

import io
import hashlib
import zipfile
import numpy as np
import pandas as pd


def read_block(archive, i):
    base = "training/" + str(i).zfill(3) + "/"

    def load(key):
        return np.load(io.BytesIO(archive.read(base + key + ".npy")), allow_pickle=False)

    return load("bits"), load("idx"), load("teacher")


def verify(data, root, result):
    table = np.load(root / "F4/tables.npz")
    folds = table["fold"]
    assert np.bincount(folds).tolist() == [79994, 9959, 2048]
    ids = table["ids"]
    peer = table["peer"]
    f = np.load(root / "F4/pairs.npz")
    use = np.flatnonzero((f["fold"] < 2) & (f["peer"] >= 0))
    np.testing.assert_array_equal(ids[:89953], use)
    np.testing.assert_array_equal(ids[peer[:89953]], f["peer"][use])
    np.testing.assert_array_equal(folds[peer], folds)
    np.testing.assert_array_equal(
        ids[peer[89953:]], pd.read_csv(root / "F4/strict_predictions.csv").peer
    )
    groups = table["group"][89953:]
    np.testing.assert_array_equal(
        groups, pd.read_csv(root / "F4/strict_predictions.csv").estimated_group
    )
    y = pd.read_csv(root / "SI/02_single_line_index.csv")[["n_resin", "type1_ratio"]].values
    np.testing.assert_allclose(y[ids[:89953]], table["train_y"], atol=1e-6)
    widths = table["raw_w"]
    selected = []
    with zipfile.ZipFile(data / "Training_features.zip") as z:
        for k in range(180):
            bits, indices, targets = read_block(z, k)
            assert targets.shape == (len(indices), 3, 256) and np.isfinite(targets).all()
            selected.extend(indices)
            start = k * 500
            measured = np.unpackbits(bits, axis=1).reshape(-1, 200, 300).sum(2)
            np.testing.assert_array_equal(measured, widths[start : start + len(bits)])
    np.testing.assert_array_equal(selected, np.flatnonzero(folds == 0))
    a = np.load(root / "LPBF/arrays.npz")
    g = a["groups"]
    assert len(g) == 54595 and set(a["core"]) | set(a["validation"]) == set(a["dev"])
    names = ["core", "validation", "evaluation"]
    for i, k in enumerate(names):
        for j in names[:i]:
            assert not set(g[a[k]]) & set(g[a[j]])
    with zipfile.ZipFile(data / "LPBF_masks.npz") as z, z.open("images.npy") as f:
        h = hashlib.sha256()
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    expected = (data / "mask_payload.sha256").read_text().split()[0]
    assert h.hexdigest() == expected
    return dict(
        train_teacher_indices=len(selected),
        validation_examples=9959,
        lpbf_frames=len(g),
        mask_payload_sha256=expected,
    )
