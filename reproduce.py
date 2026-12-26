"""Recompute numerical results from an exported data directory, without trained weights."""

import argparse, csv, hashlib, importlib, json, os, sys, shutil, tempfile, time, zipfile
from pathlib import Path

if not __debug__:
    raise RuntimeError("Assertions must be enabled. Run Python without -O.")
sys.path.insert(0, str(Path(__file__).resolve().parent))
for name in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[name] = "1"


def digest(f):
    h = hashlib.sha256()
    for b in iter(lambda: f.read(2**20), b""):
        h.update(b)
    return h.hexdigest()


def extract(file, root):
    with zipfile.ZipFile(file) as z:
        for name in z.namelist():
            if name.endswith("/"):
                continue
            target = (root / name).resolve()
            if (
                root not in target.parents
                or target.exists()
                or target.suffix
                not in {".npy", ".npz", ".csv", ".json", ".png", ".md", ".jpg", ".tif", ".txt"}
            ):
                raise ValueError(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--mode", choices=["core", "summary", "ct", "replay", "fields", "all"], default="core"
    )
    parser.add_argument("--check-files", action="store_true")
    args = parser.parse_args()
    print("Release runner", sys.executable, flush=True)
    result = args.out.resolve()
    data = args.data.resolve()
    if data == result or data in result.parents:
        raise ValueError("Keep output outside the data directory.")
    result.mkdir(exist_ok=True, parents=True)
    if list(result.iterdir()):
        raise ValueError("Use a new or empty output folder.")
    mode = args.mode
    if mode in ("all", "ct", "fields"):
        required = []
        if mode in ("all", "ct"):
            required += ["CT_173402.zip", "CT_175702.zip"]
        if mode in ("all", "fields"):
            required += ["SLA_000000_001999.npz", "Training_features.zip", "LPBF_masks.npz"]
        if any(not (data / name).exists() for name in required):
            parser.error("This extended mode requires additional source files. Use --mode core for the public dataset.")
    from core_data import prepare, check_examples
    prepare(data)
    if args.check_files and mode in ("all", "ct", "fields"):
        for line in (data / "SHA256SUMS").read_text().splitlines():
            hexdigest, name = line.split("  ", 1)
            assert Path(name).name == name
            with (data / name).open("rb") as f:
                assert digest(f) == hexdigest, name
        print("File manifest OK", flush=True)
    summary = {}
    if mode == "all":
        print("Independent verification: cached responses, no checkpoints", flush=True)
    with tempfile.TemporaryDirectory(dir=result) as tmp:
        root = Path(tmp).resolve()
        packages = sorted(data.glob("D[1-9]_*.zip"))
        assert len(packages) == 10
        for package in packages:
            extract(package, root)
        if mode in ("all", "ct"):
            with (root / "CT/scan_index.csv").open() as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == 12
            for row in rows:
                name = row["scan"]
                extract(data / f"CT_{name}.zip", root)
                vol = root / "CT" / (name + ".npy")
                import numpy as np

                x = np.load(vol, mmap_mode="r")
                assert x.shape == (512,) * 3 and x.dtype == "<u2"
                assert hashlib.sha256(x).hexdigest() == row["raw_le_u16_sha256"]
                del x
                if row["role"] not in ["before", "after"]:
                    vol.unlink()
        if mode == "core":
            check_examples(root)
        jobs = ["main_metrics", "lpbf", "contrasts", "decisions", "benchmarks", "supplement"]
        if mode in ("all", "ct", "core"):
            jobs.append("tomography")
        if mode in ("all", "replay", "core"):
            jobs.append("replay")
        if mode in ("all", "fields"):
            jobs.extend(["fields", "training_data"])
        for name in jobs:
            start = time.monotonic()
            module = importlib.import_module("curing." + name)
            summary[name] = module.verify(
                *([data] if name in ("fields", "training_data") else []), root, result,
                **({"raw_scans": mode != "core"} if name == "tomography" else {})
            )
            print(name, "OK", round(time.monotonic() - start, 1), "seconds", flush=True)
            (result / "metrics.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False), encoding="utf8"
            )
    if mode == "core":
        from tests.check_release import check
        check(data, result)
    print("Completed", mode, flush=True)


if __name__ == "__main__":
    run()
