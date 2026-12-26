"""Screen material grids, withhold contours, and compare two 1024-query protocols."""

import json
from itertools import combinations
import numpy as np
import pandas as pd
from .search import LOW, HIGH, grid, group_inputs, signed_distance
from .decisions import BoundaryResponses, load


def coverage(v, codes, threshold):
    n = v.shape[1]
    pattern = (v >= threshold).astype(int) @ (1 << np.arange(n))
    counts = np.bincount(pattern, minlength=1 << n)
    for j in range(n):
        a = counts.reshape(-1, 2, 1 << j)
        a[:, 0] += a[:, 1]
    return counts[codes]


def overlap(x, y):
    return (x & y).sum((1, 2)) / (x | y).sum((1, 2))


def withheld(src, out, obs):
    base = src / "D6_raw/benchmark"
    z = np.asarray(
        [[(j in ix) for j in range(11)] for k in range(1, 12) for ix in combinations(range(11), k)]
    )
    codes = z.astype(int) @ (1 << np.arange(11))
    ref = pd.read_csv(src / "D6_grid_subsets.csv")
    np.testing.assert_array_equal(codes, ref.subset_code)
    res = pd.read_csv(src / "D6_grid_resolution.csv")
    counts = {}
    for side in [51, 201, 101]:
        data = np.load(base / ("grid_%d.npz" % side))
        step = (HIGH - LOW) / (2 * side)
        np.testing.assert_allclose(data["m"], grid(LOW + step, HIGH - step, side), atol=1e-12)
        best = data["i"].max(1)
        if side == 201:
            ok = best >= 0.95
            counts["grid201"] = [
                int(i.sum()) for i in (ok[:, 1], ok[:, 7], ok[:, 1] & ok[:, 7], ok.all(1))
            ]
            assert counts["grid201"] == [314, 107, 78, 53]
        for threshold in (0.9, 0.925, 0.95, 0.975):
            den = coverage(best, codes, threshold)
            if side == 101:
                np.testing.assert_array_equal(den, ref["count_" + str(threshold)])
            rows = res[(res.grid == side) & (res.threshold == threshold)]
            for row in rows.itertuples():
                np.testing.assert_allclose(den[z.sum(1) == row.k].mean(), row.n_mean)
    # Select on included contours alone. Access Monte Carlo data after freezing.
    costs = data["e"].min(1).astype(float)
    settings = data["e"].argmin(1)
    picks = np.concatenate(
        [(block.astype(float) @ costs.T).argmin(1) for block in np.array_split(z, 32)]
    )
    np.testing.assert_array_equal(picks, ref["index"])
    scores = {}
    for ix in np.unique(picks):
        mc = np.load(base / "forward" / ("grid_%d.npz" % ix))
        np.testing.assert_array_equal(mc["material"], data["m"][ix])
        scores[ix] = overlap(mc["masks"].astype(bool)[settings[ix]], obs)
    rows = []
    for subset, code, ix in zip(z, codes, picks):
        for j in np.flatnonzero(~subset):
            rows.append([subset.sum(), code, ix, j + 1, settings[ix, j] + 1, scores[ix][j]])
    df = pd.DataFrame(rows, columns=["k", "subset_code", "index", "heldout", "trial_group", "mc"])
    ref = pd.read_csv(src / "D6_grid_gyroid_mc_all_heldout.csv")
    pd.testing.assert_frame_equal(df, ref[df.columns], check_dtype=False)
    df.to_csv(out / "held_out.csv", index=False)
    for k, b in df.groupby("k"):
        counts[str(k)] = [len(b), int((b.mc >= 0.95).sum()), float(b.mc.mean())]
    assert counts["1"][:2] == [110, 97] and counts["2"][:2] == [495, 495]
    return counts


def paired(root, result, targets):
    d = root / "source/D6_raw/benchmark"
    proposals = np.clip(
        np.load(root / "responses/aggregate_proposals.npy").astype(float), LOW, HIGH
    )
    frozen = load(d / "paired_history.json")
    recorded = np.load(d / "paired_inputs.npz")
    rows = []
    for j, obs in enumerate(targets):
        target = np.stack([signed_distance(q) for q in obs])
        for arm in ["aggregate", "joint"]:
            key = arm + "_" + str(j + 1)
            model = BoundaryResponses(root / "responses" / (key + ".npy"), recorded[key])
            trials = []

            def score(materials):
                assert np.all((materials >= LOW) & (materials <= HIGH))
                for start in range(0, len(materials), 8):
                    m = materials[start : start + 8]
                    y = model.predict_sdf(group_inputs(m).reshape(-1, 4)).reshape(-1, 16, 64, 96)
                    error = abs(y[:, None] - target[None, :, None]).mean((3, 4))
                    for x, a in zip(m, error):
                        trials.append((float(a.min(1).mean()), x, a.argmin(1), a.min(1)))

            if arm == "aggregate":
                pr = proposals[j]
                raw = group_inputs(np.zeros((8, 2)))
                raw[:, :, 2:] = pr
                y = model.predict_sdf(raw.reshape(-1, 4)).reshape(8, 16, 64, 96)
                err = abs(y - target[:, None]).mean((2, 3))
                np.testing.assert_allclose(err, recorded["local_errors_%d" % (j + 1)], atol=1e-7)
                top = np.argsort(err, axis=1, kind="stable")[:, :3]
                p = pr[np.arange(8)[:, None], top]
                pool = [np.median(p[:, r], axis=0) for r in range(3)] + [p[:, 0].mean(0)]
                rng = np.random.default_rng(112030 + j)
                for _ in range(5000):
                    v = p[np.arange(8), rng.integers(0, 3, 8)]
                    for x in (np.median(v, axis=0), v.mean(0)):
                        if not any(np.array_equal(x, t) for t in pool):
                            pool.append(x)
                        if len(pool) == 56:
                            break
                    if len(pool) == 56:
                        break
                score(np.clip(np.array(pool), LOW, HIGH))
            else:
                score(grid(LOW, HIGH, 6))
                center = min(trials, key=lambda v: v[0])[1]
                step = (HIGH - LOW) / 5
                score(grid(np.maximum(LOW, center - step), np.minimum(HIGH, center + step), 5))
                score(LOW + (HIGH - LOW) * np.array([[0.25, 0.25], [0.5, 0.75], [0.75, 0.5]]))
            assert model.start == 1024
            ref = next(a for a in frozen if a["task"] == j + 1 and a["arm"] == arm)["all"]
            assert len(ref) == len(trials)
            for (_, m, g, e), r in zip(trials, ref):
                np.testing.assert_array_equal(m, r["material"])
                np.testing.assert_array_equal(g, r["groups"])
                np.testing.assert_allclose(e, r["per_contour"], atol=1e-7)
            _, m, g, _ = min(trials, key=lambda v: v[0])
            mc = np.load(d / "forward" / (key + ".npz"))
            np.testing.assert_array_equal(m, mc["material"])
            v = overlap(mc["masks"].astype(bool)[g], obs)
            rows.append([j + 1, arm, model.start, v.mean(), v.min(), int(v.min() >= 0.95), *v])
    df = pd.DataFrame(
        rows,
        columns=["task", "arm", "budget", "mean_iou", "min_iou", "passed"]
        + ["IoU%d" % i for i in range(1, 9)],
    )
    ref = pd.read_csv(root / "source/D6_grid_paired_MC.csv")
    pd.testing.assert_frame_equal(df, ref[df.columns], check_dtype=False)
    df.to_csv(result / "equal_budget.csv", index=False)
    return (
        df.groupby("arm")
        .agg(mean_iou=("mean_iou", "mean"), passed=("passed", "sum"))
        .to_dict("index")
    )


def verify(root, result):
    obs = np.load(root / "source/D6_target_masks.npz")
    return dict(
        subsets=withheld(root / "source", result, obs["gyroid"].astype(bool)),
        equal_budget=paired(root, result, obs["benchmark"].astype(bool)),
    )
