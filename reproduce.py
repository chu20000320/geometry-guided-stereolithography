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
    parser.add_argument("--mode", choices=["summary", "core"], default="core")
    parser.add_argument("--check-files", action="store_true", help="Always enabled")
    args = parser.parse_args()
    result = args.out.resolve()
    data = args.data.resolve()
    if data == result or data in result.parents:
        parser.error("Choose a separate output folder")
    result.mkdir(parents=True, exist_ok=True)
    if list(result.iterdir()):
        parser.error("Output folder must be empty")
    manifest = json.loads(Path(__file__).with_name("core_files.json").read_text())
    from core_data import assemble, check_examples

    summary = {}
    with tempfile.TemporaryDirectory(dir=result) as tmp:
        root = Path(tmp).resolve()
        for name, item in manifest.items():
            f = assemble(data, root, name, item)
            with f.open("rb") as handle:
                actual = digest(handle)
            if f.stat().st_size != item["bytes"] or actual != item["sha256"]:
                raise ValueError("Wrong data version or damaged archive: " + name)
            extract(f, root)
        check_examples(root)
        jobs = [
            "main_metrics",
            "lpbf",
            "contrasts",
            "libraries",
            "decisions",
            "benchmarks",
            "tomography",
            "supplement",
        ]
        if args.mode == "core":
            jobs.append("replay")
        for job in jobs:
            print("Recomputing", job, flush=True)
            summary[job] = importlib.import_module("curing." + job).verify(root, result)
            (result / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print("Verified", args.mode, flush=True)


if __name__ == "__main__":
    run()
