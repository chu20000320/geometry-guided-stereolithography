"""Replay registered agent decisions and recompute both searches from query-response arrays."""

import json
import numpy as np
import pandas as pd
from .search import signed_distance, search


class BoundaryResponses:
    def __init__(self, folder, key):
        self.inputs = key
        self.outputs = np.load(folder, mmap_mode="r")
        self.start = 0

    def predict_sdf(self, raw):
        raw = strict(raw)
        end = self.start + len(raw)
        np.testing.assert_array_equal(raw, self.inputs[self.start : end])
        response = self.outputs[self.start : end]
        self.start = end
        return response


def illustration(root):
    def read(name):
        return json.loads((root / name).read_text(encoding="utf8"))

    example = np.load(root / "F1/layer8.npz")
    curves = pd.read_csv(root / "F1/layer8_plotted_profiles.csv")
    for label, field in [("uniform", "before"), ("inferred", "after")]:
        cut = curves[curves.row == label]
        total = cut[cut.profile == "total"].values[0, 4:].astype(float)
        contributions = cut[cut.profile == "contribution"].iloc[:, 4:]
        np.testing.assert_allclose(total, contributions.sum(axis=0), atol=1e-8)
        np.testing.assert_allclose(total, example[field][350, 500:571], atol=2e-5)


from .search import LOW, HIGH
from .masks import radial_masks
import hashlib


def strict(raw):
    x = np.asarray(raw, dtype=np.float32).copy()
    lo, hi = LOW.astype("f"), HIGH.astype("f")
    assert np.all((x[:, 2:] >= lo) & (x[:, 2:] <= hi))
    lo = np.where(lo < LOW, np.nextafter(lo, np.float32(np.inf)), lo)
    hi = np.where(hi > HIGH, np.nextafter(hi, np.float32(-np.inf)), hi)
    x[:, 2:] = np.clip(x[:, 2:], lo, hi)
    return x


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def policy(src):
    obs, lit, review, plan = [
        load(src / ("D8_response_" + n + ".json"))
        for n in ("01_observation", "02_literature", "03_definition_review", "04_planning")
    ]
    assert obs["conditions"] == "latent" and not obs["can_train"]
    assert {"power", "spot_size", "material"} <= set(obs["unknowns"])
    assert (
        lit["target_quantity"] == "target_only_rms"
        and lit["group_handling"] == "probability_weighted_16"
    )
    assert review["verdict"] == "supported" and not review["blocking_issues"]
    assert plan["conditions"] == "enumerate16" and plan["part"] == "min_over_feasible"
    assert plan["primary"] == "P" and plan["companion"] == "max_width_difference"
    return plan


def invert(masks, proposals, model):
    widths = masks.sum(2).astype(float)
    peer = abs(widths[None] - widths[:, None]).sum(2).argmax(1)
    np.testing.assert_array_equal(peer, proposals["peer"])
    m = np.clip(proposals["proposals"], LOW, HIGH)
    assert np.all((m >= LOW) & (m <= HIGH)) and np.asarray(proposals["q"]).shape == (len(masks), 4)
    target = np.stack([signed_distance(x) for x in masks])
    return search(target, m, model)


def verify(root, result):
    illustration(root)
    src = root / "source"
    d = pd.read_csv(src / "D2_index.csv", float_precision="round_trip")
    vals = d.loc[d.partition == "train", ["n_resin", "type1_ratio"]].values
    assert len(vals) == 80000
    np.testing.assert_array_equal(vals.min(0), LOW)
    np.testing.assert_array_equal(vals.max(0), HIGH)
    plan = policy(src)
    selected, log = {}, []
    for name in ("gyroid", "diamond", "channel2"):
        stage = src / "D6_raw" / name
        approved = load(src / "D8_configuration.json")
        for field in ("conditions", "ranking", "iou", "under_pct", "part", "retain"):
            assert approved[field] == plan[field]
        assert approved["new_llm_calls"] == 0 and approved["budget"] == 1024
        assert approved["low"] == LOW.tolist() and approved["high"] == HIGH.tolist()
        record = load(stage / "search.json")
        (blind,) = stage.glob("*_blind.npy")
        assert hashlib.sha256(blind.read_bytes()).hexdigest() == record["sha"]
        masks = np.load(src / "D6_target_masks.npz")[name].astype(bool)
        np.testing.assert_array_equal(masks, np.load(blind))
        inputs = np.load(stage / "sdf_inputs.npy")
        assert hashlib.sha256(inputs.tobytes()).hexdigest() == record["joint"]["input_hash"]
        assert inputs.shape == (1024, 4) and np.all(
            (inputs[:, 2:] >= LOW) & (inputs[:, 2:] <= HIGH)
        )
        model = BoundaryResponses(root / "responses" / (name + ".npy"), inputs)
        run = invert(masks, record["proposals"], model)
        saved = record["joint"]
        assert run["top3"] == saved["top3"] and model.start == run["used"] == 1024
        assert len(run["history"]) == len(saved["history"]) == 64 - len(masks)
        for v, w in zip(run["history"], saved["history"]):
            assert v["groups"] == w["groups"] and v["stage"] == w["stage"]
            np.testing.assert_array_equal(v["material"], w["material"])
            np.testing.assert_allclose(
                v["per_contour_sdf_mae"], w["per_contour_sdf_mae"], atol=1e-7
            )
        assert [x["idx"] for x in run["candidates"]] == [x["idx"] for x in saved["candidates"]]
        (result / (name + "_search.json")).write_text(json.dumps(run, indent=2))
        # Enter verification only after sealing the order and group assignments.
        passed = []
        refs = pd.read_csv(src / "D6_candidates.csv")
        with np.load(src / "D6_raw" / (name + "_volumes.npz")) as vol:
            target = np.unpackbits(vol["target"], axis=2).view(bool)
            for rank, c in enumerate(run["candidates"], 1):
                ref = refs[(refs.geometry == name) & (refs["rank"] == rank)].iloc[0]
                path = stage / ("rank%d.npz" % rank)
                with np.load(path) as a:
                    np.testing.assert_array_equal(a["material"], c["material"])
                    predicted = radial_masks(a)
                for j, m in enumerate(masks):
                    for g, p in enumerate(predicted):
                        log.append(
                            [
                                name,
                                rank,
                                j + 1,
                                g + 1,
                                (p & m).sum() / (p | m).sum(),
                                g == c["groups"][j],
                            ]
                        )
                pred = predicted[c["groups"]]
                scores = (pred & masks).sum((1, 2)) / (pred | masks).sum((1, 2))
                solid = np.unpackbits(
                    vol["full" if ref.selected else "rank%d" % rank], axis=2
                ).view(bool)
                over = float(100 * (solid & ~target).sum() / target.sum())
                under = float(100 * (~solid & target).sum() / target.sum())
                np.testing.assert_allclose(
                    [scores.mean(), scores.min(), over, under],
                    [ref.mean_iou, ref.min_iou, ref.over_pct, ref.under_pct],
                    atol=1e-10,
                )
                if scores.min() >= plan["iou"] and under <= plan["under_pct"]:
                    passed.append(
                        dict(
                            rank=rank,
                            over_pct=over,
                            under_pct=under,
                            n=c["material"][0],
                            r=c["material"][1],
                            mean_iou=float(scores.mean()),
                            min_iou=float(scores.min()),
                            groups=[i + 1 for i in c["groups"]],
                        )
                    )
        win = min(passed, key=lambda x: x["over_pct"])
        assert win["rank"] == int(refs.loc[(refs.geometry == name) & refs.selected, "rank"].item())
        selected[name] = dict(
            **win, accepted=len(passed), queries=model.start, shared_trials=len(run["history"])
        )
    scores = pd.DataFrame(log, columns=["geometry", "rank", "contour", "group", "IoU", "assigned"])
    ref = pd.read_csv(src / "D6_all_groups.csv").rename(columns={"iou": "IoU"})
    keys = ["geometry", "rank", "contour", "group"]
    pd.testing.assert_frame_equal(
        scores.sort_values(keys).reset_index(drop=True),
        ref.sort_values(keys).reset_index(drop=True),
        check_dtype=False,
    )
    scores.to_csv(result / "all_groups.csv", index=False)
    (result / "selection.json").write_text(json.dumps(selected, indent=2))
    return selected
