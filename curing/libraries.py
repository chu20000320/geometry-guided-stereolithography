"""Rebuild the library shortlist and select each part from the nine-layer screening records."""

import numpy as np
import pandas as pd


def verify(root, result):
    src = root / "source"
    bank = np.load(src / "D5_bank.npz")
    d = pd.read_csv(src / "D2_index.csv", float_precision="round_trip")
    indices = bank["ids"]
    selected = d.iloc[indices.ravel()]
    assert selected.partition.eq("train").all()
    labels = selected[["n_resin", "type1_ratio"]].round(2).to_numpy().reshape(-1, 4, 2)
    assert (labels == bank["bins"][:, None]).all()
    v = (bank["bins"] - bank["lo"]) / (bank["hi"] - bank["lo"])
    cells = np.clip((v * 4).astype(int), 0, 3)
    x = np.arange(-13, 14) * 10
    radius = np.hypot(x[:, None], x)
    r = np.arange(150) * 2 + 1

    def kernel(u):
        return np.interp(radius, r, u, right=0.0).astype(np.float32)

    surf = bank["surf"]
    tail = np.array([kernel(u[0])[radius > 50].sum() for u in surf])
    catalogue = pd.DataFrame(dict(tail=tail, region=cells @ [4, 1])).sort_values(
        "tail", kind="stable"
    )
    ids = set(catalogue.index[:12]).union(catalogue.groupby("region").head(3).index)
    assert len(ids) == 57 and ids == set(pd.read_csv(src / "D5_pool.csv").id)
    screen = pd.read_csv(src / "D5_screen.csv")
    final = pd.read_csv(src / "D5_shortlist.csv")
    answer = {}
    for part in ("gyroid", "diamond", "channel2"):
        for stage in (screen, final):
            x = stage[stage.name == part]
            assert set(x.layer) == {8, 19, 32, 45, 59, 70, 84, 97, 112}
            assert set(x.idx) == (ids if stage is screen else set(top.index))
            assert not x.duplicated(["idx", "layer"]).any()
            assert x.groupby("idx").size().eq(9).all()
            assert (x.under <= np.floor(x.area * 0.0015)).all()
            top = (
                x.groupby("idx")[["over", "under", "area"]]
                .sum()
                .sort_values(["over", "under"])
                .head(4)
            )
        top.to_csv(result / (part + "_shortlist.csv"))
        idx = int(top.index[0])
        answer[part] = idx
        arch = np.load(src / ("D5_" + part + "_kernels.npz"))
        np.testing.assert_array_equal(
            np.stack([kernel(y) for y in surf[idx]]), arch["design_kernels"]
        )
        masks = np.unpackbits(bank["masks"][idx, arch["group"] - 1], axis=1).reshape(12, 200, 300)
        np.testing.assert_array_equal(masks, np.load(src / "D6_target_masks.npz")[part])
    return answer
