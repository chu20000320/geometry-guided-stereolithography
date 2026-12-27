"""Independent checks on supplementary tables, acquisition records and channel topology."""

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from .decisions import load
from .search import LOW, HIGH


def connectivity(src):
    ref = pd.read_csv(src / "D6_channel_lumen.csv")
    with np.load(src / "D6_raw/channel2_volumes.npz") as z:
        t = np.unpackbits(z["target"], axis=2).view(bool)
        for row in ref.itertuples():
            void = ~np.unpackbits(z[row.arm], axis=2).view(bool)
            retained = void & ~t
            np.testing.assert_allclose(
                [
                    100 * (1 - retained.sum() / (~t).sum()),
                    (void & t).sum() * 5e-6,
                    void[48:72, 355:475, 500].sum() * 0.0005,
                ],
                [row.loss_pct, row.excess_void_mm3, row.section_open_mm2],
                atol=1e-8,
            )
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
    rows = pd.read_csv(src / "D1_single_line.csv").query("law=='linear'")
    keys = [
        "material_group",
        "oppea_fraction",
        "hdda_fraction",
        "pptta_fraction",
        "powder_small_volume_fraction",
        "n_assumed",
    ]
    assert rows.groupby("material_group").power_mw.nunique().eq(4).all()
    recipes = rows[keys].drop_duplicates()
    assert len(recipes) == recipes.material_group.nunique() == 7
    recipes.to_csv(result / "formulations.csv", index=False)
    return dict(objectives=len(scores), recipes=len(recipes), channel_checks=connectivity(src))
