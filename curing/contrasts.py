"""Bootstrap by independent material source, retaining the four powers together."""

import numpy as np
import pandas as pd


def verify(root, result):
    p = pd.read_csv(root / "F4/strict_predictions.csv")
    ref = pd.read_csv(root / "F4/Fig4d_ABOP.csv")
    clusters = p.source.to_numpy().reshape(-1, 4)
    assert np.all(clusters == clusters[:, 0:1]) and len(set(clusters[:, 0])) == 512
    rng = np.random.default_rng(2701)
    weights = rng.multinomial(512, np.full(512, 1 / 512), size=10000).astype("f") / 512
    rows = []
    for key in ("n", "r"):
        y = p[key].to_numpy()
        for arm in "ABOP":
            err = np.stack([p[f"{arm}_{s}_{key}"].values - y for s in (42, 137, 719)])
            reference = ref[(ref.arm == arm) & (ref.parameter == key)].iloc[0]
            r2 = 1 - np.sum(err**2, axis=1) / np.sum((y - y.mean()) ** 2)
            per = np.abs(err).mean(0).reshape(512, 4).mean(1)
            np.testing.assert_allclose(
                [per.mean(), r2.mean()], [reference.MAE, reference.R2], atol=1e-7
            )
            if arm == "A":
                base = per
            lo, hi = np.quantile(weights @ (base - per), [0.025, 0.975])
            if arm != "A":
                np.testing.assert_allclose(
                    [lo, hi], [reference.low95_absolute, reference.high95_absolute], atol=1e-7
                )
            rows.append(
                [key, arm, per.mean(), r2.mean(), 100 * (1 - per.mean() / base.mean()), lo, hi]
            )
    df = pd.DataFrame(
        rows,
        columns=[
            "parameter",
            "arm",
            "mae",
            "r2",
            "reduction_pct",
            "low95_absolute",
            "high95_absolute",
        ],
    )
    df["method"] = df.arm.map({"A": "Base", "B": "FC", "O": "FD", "P": "FC+FD"})
    df.to_csv(result / "material.csv", index=False)
    return df.to_dict("records")
