"""Restore missing archives from numbered parts and verify the archived field examples."""

from pathlib import Path
import hashlib, shutil, tempfile


def assemble(directory, output, name, record):
    direct = directory / name
    if direct.is_file():
        return direct
    target = output / name
    parts = sorted(directory.glob(name + ".[0-9][0-9][0-9]"))
    if not parts:
        raise FileNotFoundError(direct)
    with target.open("xb") as dest:
        for index, part in enumerate(parts, 1):
            if part.name != name + ".%03d" % index:
                raise ValueError("Non-consecutive parts for " + name)
            with part.open("rb") as source:
                shutil.copyfileobj(source, dest, 1048576)
    if target.stat().st_size != record["bytes"]:
        raise ValueError("Incomplete download for " + name)
    return target


def check_examples(root):
    import numpy as np
    from curing.fields import geometry

    with np.load(root / "F3/field_contour.npz") as sample:
        np.testing.assert_array_equal(geometry(sample["dose"]), sample["mask"])
    with np.load(root / "source/D3_example.npz") as pair:
        for key in ("target", "companion"):
            dose = pair[key + "_dose"]
            mask = pair[key + "_mask"]
            assert dose.shape == mask.shape == (200, 300)
            assert np.isfinite(dose).all() and mask.any()
        np.testing.assert_allclose(pair["companion_dose"], 2 * pair["target_dose"])
