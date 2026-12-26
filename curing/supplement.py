"""Independent checks on supplementary tables, acquisition records and channel topology."""

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from .decisions import load
from .search import LOW, HIGH


def connectivity(src):
    ref = pd.read_csv(src / "D6_channel2_connectivity.csv")
    with np.load(src / "D6_raw/channel2_volumes.npz") as z:
        t = np.unpackbits(z["target"], axis=2).view(bool)
        for row in ref.itertuples():
            void = ~np.unpackbits(z[row.arm], axis=2).view(bool)
            retained = void & ~t
            ids, n = ndi.label(retained)
            linked = (set(np.unique(ids[:, :, 0])) & set(np.unique(ids[:, :, -1]))) - {0}
            assert bool(linked) == row.connected and n == row.components
            connected = sum(np.count_nonzero(ids == x) for x in linked)
            del ids
            ids, total = ndi.label(void)
            labels = np.unique(ids[retained])
            assert len(labels) == 1 and total == row.total_void_components
            path = ids == labels[0]
            del ids
            sides = sum(np.count_nonzero(x) for x in (path[0], path[-1], path[:, 0], path[:, -1]))
            assert sides == row.side_face_voxels
            assert [ndi.label(path[:, :, i])[1] for i in (0, -1)] == [
                row.left_ports,
                row.right_ports,
            ]
            np.testing.assert_allclose(
                [100 * connected / (~t).sum(), retained.sum() / (path | ~t).sum()],
                [row.port_connected_pct, row.lumen_iou],
            )
    return len(ref)


def verify(root, result):
    src = root / "source"
    d = pd.read_csv(src / "D4_matched_predictions.csv")
    old = pd.read_csv(root / "F4/strict_predictions.csv")
    keys = ["source", "target", "peer"]
    pd.testing.assert_frame_equal(
        d[old.columns].sort_values(keys).reset_index(drop=True),
        old.sort_values(keys).reset_index(drop=True),
    )
    scores = pd.read_csv(src / "D4_scores.csv")
    for row in scores.itertuples():
        for key in ("n", "r"):
            delta = (
                d[[row.arm + "_" + str(k) + "_" + key for k in (42, 137, 719)]].values
                - d[key].values[:, None]
            )
            np.testing.assert_allclose(
                [abs(delta).mean(), 1 - (delta**2).mean() / d[key].var(ddof=0)],
                [getattr(row, "mae_" + key), getattr(row, "r2_" + key)],
                atol=1e-7,
            )
    bench = src / "D6_raw/benchmark"
    obs = np.load(src / "D6_target_masks.npz")["gyroid"].astype(bool)
    edges = pd.read_csv(src / "D6_grid_boundary_check.csv")
    for row in edges.itertuples():
        mc = np.load(bench / "forward" / ("edge_%d.npz" % row.index))["masks"].astype(bool)
        per = np.array([[(p & q).sum() / (p | q).sum() for q in obs] for p in mc])
        saved = np.load(bench / "forward" / ("edge_iou_%d.npz" % row.index))
        np.testing.assert_allclose(per, saved["mc"], atol=1e-7)
        np.testing.assert_allclose(per.max(0).min(), row.mc_all)
    trials = pd.read_csv(src / "D6_grid_common_trials.csv")
    cols = ["mean_iou", "min_iou", "passed", "any4", "sdf"]
    agg = trials.groupby(["budget", "arm"])[cols].mean()
    ref = pd.read_csv(src / "D6_grid_common_summary.csv").set_index(["budget", "arm"])
    np.testing.assert_allclose(agg, ref.loc[agg.index, cols], atol=1e-6)
    assert len(trials) == 8000 and trials.repeat.nunique() == 100
    all_sdf = load(src / "D6_sdf.json")
    assert sum(x["n"] for x in all_sdf.values()) == 10000
    for name in ("gyroid", "diamond", "channel2"):
        records = load(src / ("D8_" + name + "_events.json"))
        assert [x["action"] for x in records] == [
            "TASK_SUBMITTED",
            "OBSERVATION_REVIEW",
            "KNOWLEDGE_REVIEW",
            "HYPOTHESIS_REVIEW",
            "CAPABILITY_PLAN",
            "MODEL_BUNDLE_REGISTERED",
            "MATERIAL_CANDIDATE_PROPOSED",
            "TPMS_SHARED_MATERIAL_SEARCHED",
            "TPMS_CANDIDATES_VERIFIED",
            "TPMS_PART_REPLAYED",
            "DECISION",
        ]
        assert load(src / ("D8_" + name + "_plan.json")) == load(
            src / "D6_raw/stage2" / name / "plan.json"
        )
    runs = pd.read_csv(src / "D9_paired_runs.csv")
    return dict(
        objectives=len(scores),
        grid_edge_tests=len(edges),
        common_budget_runs=len(trials),
        sdf_iou=float(np.mean([v["sign_iou"] for v in all_sdf.values()])),
        paired_f1=runs[["Direct F1", "Agent F1"]].mean().tolist(),
        channel_checks=connectivity(src),
    )
