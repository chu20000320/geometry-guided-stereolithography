import json, hashlib
import numpy as np
import pandas as pd
from scipy.ndimage import label, binary_fill_holes


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def close(a, b, tol=1e-8):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol)


csv = pd.read_csv


def score(c):
    return np.mean(2 * np.diag(c) / (c.sum(0) + c.sum(1)))


def verify(root, result):
    audit = {}
    D = root
    T = D / "SI"
    q = D / "LPBF"
    a = np.load(q / "arrays.npz")
    ev = a["evaluation"]
    y = a["y"][ev]
    assert len(ev) == 11248 and len(set(a["groups"][ev])) == 38 and len(a["dev"]) == 43347
    assert not set(a["groups"][ev]) & set(a["groups"][a["dev"]])

    frame = csv(q / "source_images.csv").iloc[ev][["simulation", "frame"]].copy()
    frame["recorded"] = y
    assert not frame.duplicated(["simulation", "frame"]).any()
    pairs = csv(D / "LPBF/paired_runs.csv")
    counts = csv(D / "LPBF/five_class_counts.csv")
    si5 = csv(T / "08_five_state.csv")
    for arm, name in [("agent", "Agent"), ("agent_no_intermediate", "Direct")]:
        for seed in range(20261104, 20261107):
            root = q / arm / str(seed)
            for sub in ["task"] + (
                ["physics_inner0", "physics_inner1", "physics_outer"] if arm == "agent" else []
            ):
                v = root / sub
                assert (v / "predictions.npz").exists()
            z = np.load(root / "task/predictions.npz")
            assert np.array_equal(z["rows"], ev)
            pred = z["prediction"].argmax(1)
            frame[f"{name}_{seed}"] = pred
            c = np.bincount(5 * y.astype(int) + pred, minlength=25).reshape(5, 5)
            close(
                c,
                counts[(counts.Workflow.str.startswith(name)) & (counts.Seed == seed)].iloc[:, 3:],
            )
            values = score(c), np.trace(c) / len(ev)
            close(
                values,
                si5[(si5.arm == arm) & (si5.seed == seed)][["macro_f1", "accuracy"]].values[0],
            )
            r = pairs[pairs.Seed == seed].iloc[0]
            close(values, [r[name + " F1"], r[name + " accuracy (%)"] / 100])

    pd.testing.assert_frame_equal(
        frame.reset_index(drop=True), csv(D / "LPBF/five_class_predictions.csv"), check_dtype=False
    )
    frame.to_csv(result / "five_class_predictions.csv", index=False)
    audit["five_state"] = si5.groupby("arm")[["accuracy", "macro_f1"]].mean().to_dict()
    g = csv(T / "08_held_out_frames.csv")
    stat = csv(D / "LPBF/three_class.csv")
    assert (
        len(g) == 4608
        and g.experiment_id.nunique() == 192
        and g.groupby("experiment_id").fold.nunique().max() == 1
    )
    for i in range(3):
        z = g
        prob = np.zeros((len(g), 3))
        seen = []
        for k in range(5):
            with np.load(q / f"three/{i}_{k}.npz") as w:
                prob[w["rows"]] = w["predictions"]
                seen.extend(w["rows"])
                assert (g.fold.values[w["rows"]] == k + 1).all()
        assert sorted(seen) == list(range(4608))
        pred = prob.argmax(axis=1)
        g[g.columns[4 + i] + "_keyhole_p"] = prob[:, 2]
        close(pred, z[["Reference", "Descriptors", "Sampling"][i]])
        for j in range(6):
            take = (z.fold == j) if j else (z.fold > 0)
            cm = np.bincount(
                3 * z.target_index.values[take] + np.asarray(pred)[take], minlength=9
            ).reshape(3, 3)
            close(score(cm), stat.iloc[i]["Fold " + str(j) if j else "Pooled F1"])
        take = (z.label_method == "human-verified") & (pred == 2)
        close(
            [sum(take & (z.target_index == 2)), sum(take & (z.target_index != 2))],
            stat.iloc[i][["TP", "FP"]].astype(int).values,
        )
    audit["three_class_macro_f1"] = stat["Pooled F1"].to_list()

    pd.testing.assert_frame_equal(g, csv(q / "three_class_predictions.csv"), check_dtype=False)
    g.to_csv(result / "three_class_predictions.csv", index=False)
    return audit
