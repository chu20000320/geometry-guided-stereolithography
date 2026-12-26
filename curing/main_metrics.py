import json, hashlib
import numpy as np
import pandas as pd
from scipy.ndimage import label, binary_fill_holes


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def close(a, b, tol=1e-8):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol)


csv = pd.read_csv


def verify(root, result):
    audit = {}
    D = root

    T = D / "SI"
    idx = csv(T / "02_single_line_index.csv").sort_values("sample_id")

    lab = csv(root / "optics/labels.csv").sort_values("sample_id")
    assert lab.sample_id.tolist() == idx.sample_id.tolist()
    assert lab.groupby("batch_id").size().eq(8).all()
    assert lab.groupby("batch_id").mc_seeds.nunique().eq(1).all()
    close(lab[["laser_power", "beam_width", "n_resin", "type1_ratio"]], idx.iloc[:, 1:5], 1e-7)
    close(lab[["depth_px", "max_width"]].values * 2, idx.iloc[:, 5:], 1e-6)
    g = idx[(idx.laser_power == 80) & (idx.beam_width == 25000)]
    bins = csv(T / "02_response_bins.csv")
    for (vary, other, center, tol), values in bins.groupby(
        ["vary", "condition", "center", "tolerance"]
    ):
        edges = np.linspace(g[vary].min(), g[vary].max(), 13)
        subset = g[abs(g[other] - center) <= tol].copy()
        subset["bin"] = pd.cut(subset[vary], edges, labels=False, include_lowest=True)
        stats = subset.groupby("bin").agg(
            x=(vary, "median"),
            depth=("depth_um", "median"),
            width=("width_um", "median"),
            count=(vary, "size"),
        )
        close(stats.values, values[["x", "depth", "width", "count"]].values)
    audit["F3d_bins"] = len(bins)
    f = np.load(D / "F4/pairs.npz")
    fold = f["fold"]
    peer = f["peer"]
    k = peer >= 0
    assert np.bincount(fold).tolist() == [80000, 10000, 10000]
    assert np.array_equal(fold[k], fold[peer[k]]) and not np.any(np.where(k)[0] == peer[k])
    v = lab[["n_resin", "type1_ratio"]].round(2).values
    assert np.array_equal(v[k], v[peer[k]])

    pairs = csv(D / "F4/split_and_pairs.csv")
    assert np.array_equal(pairs.companion_index0, peer)
    assert np.array_equal(pairs.partition, np.array(["train", "validation", "test"])[fold])
    x = csv(T / "01_single_line.csv")
    x = x[x.law == "linear"]
    assert len(x) == 28 and x.main_figure.sum() == 24
    audit["F3b"] = {
        str(len(i)): i[["depth_residual_um", "width_residual_um"]].abs().mean().tolist()
        for i in [x[x.main_figure], x]
    }
    u = csv(T / "02_repeated_seeds.csv")
    audit["repeatability"] = u[u.type1_ratio == 0.1][["depth_um", "smooth_depth_um"]].std().tolist()
    audit["split_eligible"] = np.bincount(fold[k]).tolist()
    print("F3 OK", audit["F3b"], flush=True)
    for method in ["none", "true", "predicted"]:
        z = csv(T / ("03_material_" + method + ".csv"))
        assert len(z) == 2048
        audit["F4a_" + method] = [
            float((z[x + "_true"] - z[x + "_pred"]).abs().mean()) for x in ["n", "r"]
        ]
    p = csv(T / "03_paired_spreads.csv")
    assert len(p) == 8192 and p.pair_id.nunique() == 2048
    for row in csv(T / "03_descriptor_errors.csv").itertuples():
        d = p[p.depth == row.depth]
        col = "single_um" if row.arm == "without_companion" else "pair_um"
        val = np.mean(
            [
                1
                - ((q[col] - q.truth_um) ** 2).sum() / ((q.truth_um - q.truth_um.mean()) ** 2).sum()
                for _, q in d.groupby("group_zero_based")
            ]
        )
        close(val, row.group_macro_r2, 2e-5)

    pred = csv(D / "F4/strict_predictions.csv")
    assert pred.source.nunique() == 512 and len(pred) == 2048
    cols = []
    for row in csv(D / "F4/Fig4d_ABOP.csv").itertuples():
        for seed in [42, 137, 719]:
            key = f"{row.arm}_{seed}_{row.parameter}"
            cols.append(key)
            mae = (pred[key] - pred[row.parameter]).abs().mean()
            close(mae, getattr(row, "MAE_seed_" + str(seed)), 1e-7)
    truth = np.load(D / "F4/truth.npz")
    mask = truth["exact"].astype(bool)
    ids = truth["ids"][mask]
    assert mask.sum() == 2048 and len(set(ids)) == 2048
    assert not set(pred.source) & set(np.where(fold != 2)[0])
    assert pred.groupby("source").size().eq(4).all()
    for m in ["true", "none", "predicted"]:
        b = np.load(D / "F4" / (m + "_test.npz"))
        u = csv(T / ("03_material_" + m + ".csv")).set_index("pair_id").loc[ids]
        assert np.array_equal(b["ids"], truth["ids"])
        close(u[["n_pred", "r_pred"]], b["material"][mask], 2e-7)
        close(u[["n_true", "r_true"]], truth["material"][mask], 2e-7)
    for m, f in [("pair_um", "predicted_test.npz"), ("single_um", "single/test.npz")]:
        b = np.load(D / "F4" / f)
        assert np.array_equal(b["ids"], truth["ids"])
        close(
            p.pivot(index="pair_id", columns="depth", values=m).loc[ids].values,
            b["physics"][mask] * 2,
            3e-5,
        )
    z = p[p.depth == 0.3].set_index("pair_id").loc[ids]
    assert set(z.target_row) == set(pred.target)
    audit["strict_targets_same_ids"] = True
    return audit
