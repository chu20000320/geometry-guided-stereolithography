import numpy as np

POWERS = (60.0, 80.0, 100.0, 120.0)
BEAMS = (17500.0, 20000.0, 25000.0, 30000.0)


def grid(low, high, n):
    return np.array(
        [(a, b) for a in np.linspace(low[0], high[0], n) for b in np.linspace(low[1], high[1], n)]
    )


INPUT_BOUNDS = np.asarray([[60, 120], [17500, 30000], [1.35, 1.67], [0, 1]], np.float32)


def signed_distance(mask: np.ndarray) -> np.ndarray:
    from scipy.ndimage import distance_transform_edt

    rows = np.rint(np.linspace(0, 199, 64)).astype(int)
    cols = np.rint(np.linspace(0, 299, 96)).astype(int)
    b = np.asarray(mask[np.ix_(rows, cols)], bool)
    spacing = (1 / 63, 1 / 95)
    return (
        distance_transform_edt(b, sampling=spacing) - distance_transform_edt(~b, sampling=spacing)
    ).astype(np.float32)


def group_inputs(materials: np.ndarray) -> np.ndarray:
    m = np.atleast_2d(materials).astype(np.float32)
    out = np.empty((len(m), 16, 4), np.float32)
    for group, (power, beam) in enumerate((p, b) for p in POWERS for b in BEAMS):
        out[:, group, 0] = power
        out[:, group, 1] = beam
    out[:, :, 2:] = m[:, None, :]
    return out


def normalized(inputs: np.ndarray) -> np.ndarray:
    scaled = 2 * (inputs - INPUT_BOUNDS[:, 0]) / (INPUT_BOUNDS[:, 1] - INPUT_BOUNDS[:, 0]) - 1
    if np.max(np.abs(scaled)) > 1.0001:
        raise ValueError("SDF input outside registered corrected-100k domain")
    return scaled.astype(np.float32)


def make_sdf_model():
    import torch
    from torch import nn

    class SDFNet16(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Sequential(
                nn.Linear(18, 128), nn.GELU(), nn.Linear(128, 64 * 8 * 12), nn.GELU()
            )
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(64, 48, 4, 2, 1),
                nn.GELU(),
                nn.ConvTranspose2d(48, 32, 4, 2, 1),
                nn.GELU(),
                nn.ConvTranspose2d(32, 16, 4, 2, 1),
                nn.GELU(),
                nn.Conv2d(16, 1, 3, padding=1),
            )

        def forward(self, values):
            power = values[:, 0, None]
            beam = values[:, 1, None]
            p_centers = values.new_tensor([-1.0, -1 / 3, 1 / 3, 1.0])
            b_centers = values.new_tensor([-1.0, -0.6, 0.2, 1.0])
            p_index = torch.abs(power - p_centers[None]).argmin(dim=1)
            b_index = torch.abs(beam - b_centers[None]).argmin(dim=1)
            group = p_index * 4 + b_index
            onehot = nn.functional.one_hot(group, num_classes=16).to(values.dtype)
            features = torch.cat([onehot, values[:, 2:]], dim=1)
            return self.decoder(self.fc(features).view(-1, 64, 8, 12))[:, 0]

    return SDFNet16()


LOW = np.array([1.4751786467721957, 0.0945234452886957])
HIGH = np.array([1.6607843714362676, 0.9999813390771344])


def search(target, props, model):
    n = len(target)
    cap = 1024
    budget = cap // 16 - n
    assert props.shape == (n, 16, 2)
    raw = np.broadcast_to(group_inputs([[1.5, 0.5]])[0], (n, 16, 4)).copy()
    raw[:, :, 2:] = props
    pred = model.predict_sdf(raw.reshape(-1, 4)).reshape(n, 16, 64, 96)
    top = np.argsort(abs(pred - target[:, None]).mean((-1, -2)), axis=1, kind="stable")[:, :3]
    v = props[np.arange(n)[:, None], top].reshape(-1, 2)
    low = np.maximum(LOW, np.quantile(v, 0.1, axis=0) - [0.02, 0.1])
    high = np.minimum(HIGH, np.quantile(v, 0.9, axis=0) + [0.02, 0.1])
    cell = (high - low) / 4
    assert (cell > 0).all()
    history = []
    seen = set()

    def score(c):
        return c["sdf_mae"]

    def evaluate(ms, stage):
        new = []
        for m in ms:
            if len(history) + len(new) >= budget:
                break
            if (m < LOW - 1e-10).any() or (m > HIGH + 1e-10).any():
                continue
            z = np.clip(m, LOW, HIGH)
            key = tuple(np.round(z, 7))
            if key not in seen:
                new.append(z)
                seen.add(key)
        if not new:
            return
        pred = model.predict_sdf(group_inputs(np.asarray(new)).reshape(-1, 4)).reshape(
            len(new), 16, 64, 96
        )
        err = np.abs(pred[:, None] - target[None, :, None]).mean((-1, -2))
        for m, g, s in zip(new, err.argmin(2), err.min(2)):
            history.append(
                dict(
                    material=m.tolist(),
                    groups=g.tolist(),
                    sdf_mae=float(s.mean()),
                    per_contour_sdf_mae=s.tolist(),
                    stage=stage,
                    idx=len(history),
                )
            )

    evaluate(grid(LOW, HIGH, 3), "global")
    evaluate(grid(low, high, 5), "guided")
    coarse = sorted(history, key=score)
    first = np.array(coarse[0]["material"])
    second = next(x for x in coarse if np.max(np.abs((first - x["material"]) / cell)) >= 1 - 1e-7)
    anchors = [coarse[0], second]
    for i, c in enumerate(anchors, 1):
        z = np.array(c["material"])
        evaluate(grid(z - cell / 2, z + cell / 2, 3), "half_step_" + str(i))
    # Spend remaining evaluations around the pooled best on the original fine lattice.
    # Pair opposite displacements at each radius. Skip duplicate and out-of-bounds proposals.
    best = min(history, key=score)
    z = np.array(best["material"])
    fine = grid(np.maximum(LOW, z - [0.01, 0.05]), np.minimum(HIGH, z + [0.01, 0.05]), 5).reshape(
        5, 5, 2
    )
    order = sorted(
        [(a, b) for a in range(-2, 3) for b in range(-2, 3)],
        key=lambda t: (t[0] ** 2 + t[1] ** 2, abs(t[1]), t[0] * t[1], t),
    )
    evaluate([fine[2 + i, 2 + j] for i, j in order], "fine")
    if len(history) < budget:
        evaluate(
            grid(np.maximum(LOW, z - [0.01, 0.05]), np.minimum(HIGH, z + [0.01, 0.05]), 9), "fill"
        )
    used = (len(history) + n) * 16
    assert used == cap and len(seen) == budget and np.isfinite([score(x) for x in history]).all()
    return dict(
        used=used,
        proposal_calls=16 * n,
        top3=top.tolist(),
        low=low.tolist(),
        high=high.tolist(),
        anchors=[x["idx"] for x in anchors],
        fine_anchor=best["idx"],
        history=history,
        candidates=sorted(history, key=score)[:4],
    )
