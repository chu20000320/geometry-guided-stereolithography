"""Validate source mappings, package contents and the results of an offline run."""

import csv
import hashlib
import json
from pathlib import Path
import argparse
import zipfile, sys, tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core_data import assemble


def digest(handle):
    value = hashlib.sha256()
    for block in iter(lambda: handle.read(1048576), b""):
        value.update(block)
    return value.hexdigest()


def check(data, results):
    root = Path(__file__).resolve().parents[1]
    with (root / "file_index.csv").open(encoding="utf8") as fp:
        index = list(csv.DictReader(fp))
    files = {r["member"]: r for r in index}
    assert len(files) == len(index)
    with (root / "figure_map.csv").open(encoding="utf8") as fp:
        refs = list(csv.DictReader(fp))
    assert {r["panel"].split(". ")[1][0] for r in refs} == set("123456")
    for kind in ["figure", "table"]:
        with (root / (kind + "_source_index.csv")).open(encoding="utf8") as fp:
            for r in csv.DictReader(fp):
                for f in r["source"].split(" | "):
                    assert "source/" + f in files, f
    for r in refs:
        for k in r["source_files"].split(" | "):
            if k:
                assert k in files and files[k]["archive"] in r["data_packages"].split(" | "), k
        for f in r["programs"].split(" | "):
            if f:
                assert (root / f).is_file()
    count = 0
    inventory = json.loads((root / "core_files.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        for name, record in inventory.items():
            p = assemble(data, Path(tmp), name, record)
            with zipfile.ZipFile(p) as archive:
                assert len(set(archive.namelist())) == len(archive.infolist())
                for i in archive.infolist():
                    rec = files[i.filename]
                    assert p.name == rec["archive"] and i.file_size == int(rec["bytes"])
                    with archive.open(i) as handle:
                        assert digest(handle) == rec["sha256"]
                    count += 1
    assert count == len(files)
    metrics = json.loads((results / "metrics.json").read_text())
    expected = json.loads((root / "validation/expected_metrics.json").read_text())

    def compare(got, reference):
        if isinstance(reference, dict):
            for name, v in reference.items():
                compare(got[name], v)
        elif isinstance(reference, list):
            assert len(got) == len(reference)
            for a, b in zip(got, reference):
                compare(a, b)
        elif isinstance(reference, float):
            assert abs(got - reference) < 1.0e-7, (got, reference)
        else:
            assert got == reference, (got, reference)

    assert metrics.keys() == expected.keys()
    compare(metrics, expected)
    print(len(refs), "panel and table entries,", count, "archive members, numerical checks passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions.")
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    a = p.parse_args()
    check(a.data, a.results)
