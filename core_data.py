"""Validate the ten public archives, rebuilding the split ZIPs on demand."""
import hashlib
import json
import shutil
import tempfile
from pathlib import Path


def validate(path, size, checksum):
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError("Missing or incomplete file: " + str(path))
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != checksum:
        raise ValueError("SHA-256 mismatch: " + path.name)


def prepare(directory):
    manifest = json.loads(Path(__file__).with_name("core_files.json").read_text())
    if len(manifest) != 10 or sum(m["bytes"] for m in manifest.values()) != 627261023:
        raise ValueError("Unexpected core inventory")
    for name, record in manifest.items():
        target = directory / name
        if target.is_file():
            validate(target, record["bytes"], record["sha256"])
            continue
        if name in record["files"]:
            raise FileNotFoundError(target)
        # Only commit a complete, byte-identical archive. Keep the source parts.
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            joined = Path(tmp) / name
            with joined.open("xb") as output:
                for part, (size, sha, _) in sorted(record["files"].items()):
                    path = directory / part
                    validate(path, size, sha)
                    with path.open("rb") as source:
                        shutil.copyfileobj(source, output, length=1048576)
            validate(joined, record["bytes"], record["sha256"])
            if target.exists():
                raise FileExistsError(target)
            joined.rename(target)
    print("Core data verified: 10 archives, 627,261,023 bytes", flush=True)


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
