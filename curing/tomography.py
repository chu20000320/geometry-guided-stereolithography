import json, hashlib
import numpy as np
import pandas as pd
from scipy.ndimage import label, binary_fill_holes


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def close(a, b, tol=1e-8):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol)


import scipy.ndimage as ndi
from skimage.measure import marching_cubes

unit = np.array([0.05, 0.02, 0.02])


def lineim(arr, p, n, t, sp=unit):
    ij = (p[:, None, :] + t[None, :, None] * n[:, None, :]) / sp
    return ndi.map_coordinates(arr, ij.transpose(2, 0, 1), order=1, output=np.float32)


def edges(lines, t, thr=0.5):
    # distance to first threshold crossing from the centre with a sustained gap
    a = lines < thr
    z = np.lib.stride_tricks.sliding_window_view(a, 6, axis=1).all(2)
    k = np.argmax(z, 1)
    i = np.arange(len(k))
    u = lines[i, k]
    v = lines[i, k - 1]
    pos = t[k] - (t[1] - t[0]) * np.clip((thr - u) / np.maximum(v - u, 1.0e-6), 0, 1)
    pos[(k == 0) | a[:, 0]] = np.nan
    return pos


def normalpts(c):
    # area-uniform draws from smoothed surface of central gyroid cell
    s = ndi.gaussian_filter(c.astype("f"), 0.055 / unit)
    v, f, _, _ = marching_cubes(s, level=0.5, spacing=unit)
    tri = v[f]
    cen = tri.mean(1) / unit
    ii = np.all((cen >= [14.5, 34.5, 34.5]) & (cen < [74.5, 184.5, 184.5]), 1)
    tri = tri[ii]
    w = np.linalg.norm(np.cross(tri[:, 0] - tri[:, 1], tri[:, 2] - tri[:, 1]), axis=1)
    rng = np.random.default_rng(546)
    p = (
        tri[rng.choice(len(w), 9000, p=w / w.sum())] * rng.dirichlet([1] * 3, 9000)[:, :, None]
    ).sum(1)
    n = np.stack([ndi.map_coordinates(g, (p / unit).T, order=1) for g in np.gradient(s, *unit)], 1)
    n /= np.linalg.norm(n, axis=1)[:, None]
    mid = p + 0.096 * n
    t = np.arange(0, 0.46, 0.01)
    m = edges(lineim(c, mid, -n, t), t)
    b = edges(lineim(c, mid, n, t), t)
    mid += ((b - m) / 2)[:, None] * n
    keep = np.all(
        (mid / unit >= [14.5, 34.5, 34.5]) & (mid / unit < [74.5, 184.5, 184.5]), 1
    ) & np.isfinite(mid).all(1)
    print("initial", keep.sum(), np.nanpercentile(m + b, [1, 50, 99]), flush=True)
    return np.tile(mid[keep][:3500], (4, 1)) + np.repeat(
        [[0, 0, 0], [0, 3, 0], [0, 0, 3], [0, 3, 3]], 3500, 0
    ), np.tile(n[keep][:3500], (4, 1))


def profile(arr, p, n, sp=unit):
    t = np.arange(0, 0.471, 0.01)
    return np.stack([lineim(arr, p, n * i, t, sp) for i in [-1, 1]])


def walls(a, thr):
    e, f = [edges(q, np.arange(0, 0.471, 0.01), thr) for q in a]
    return (e + f) * 1000


def verify(root, result, raw_scans=True):
    Q = root / "CT"
    source = root / "source"
    probes_table = pd.read_csv(source / "D7_probes.csv")
    cols = ["print_left", "print_right", "target", "uniform", "inferred"]
    v = probes_table[cols].values.T
    a = probes_table.degrees.values
    assert v.shape == (5, 13440)
    ref = np.load(source / "D7_raw/reference.npz")
    index = pd.read_csv(source / "D7_sections.csv")
    planes = index.array_index.to_numpy()
    assert sorted(planes) == list(range(60))
    scores = []
    for scan, col in [("173402", "before"), ("175702", "after")]:
        x = np.load(source / ("D7_raw/" + scan + ".npz"))["CT"]
        y = ref["CAD"]
        score = ((x & y).sum((1, 2)) / (x | y).sum((1, 2)))[planes]
        np.testing.assert_allclose(score, index[col])
        scores.append(score)
    index[["before", "after"]] = np.column_stack(scores)
    index.to_csv(result / "ct_sections.csv", index=False)
    selected = read(result / "selection.json")["gyroid"]["rank"]
    with np.load(source / "D6_raw/gyroid_volumes.npz") as data:
        vs = [
            np.unpackbits(data[key][15:105], axis=2)[:, ::2, ::2][:, 115:485, 115:485].astype(bool)
            for key in ("target", "uniform", "r" + str(selected))
        ]
    p, n = normalpts(vs[0])
    np.testing.assert_allclose(n, ref["normals_zyx"])
    probes = np.rint(p / unit - [15, 35, 35]).astype(int)
    np.testing.assert_array_equal(probes, ref["probes"])
    pred = np.stack([walls(profile(vol, p, n), 0.5) for vol in vs])
    kept = np.isfinite(pred).all(0)
    for t in ["173402", "175702"]:
        u = np.load(source / "D7_raw" / (t + ".npz"))
        kept &= ~u["exclude"][tuple(probes.T)] & np.isfinite(u["t_um"])
    i = np.flatnonzero(kept)
    assert len(i) == len(np.unique(p[i], axis=0)) == 13440
    np.testing.assert_allclose(p[i], probes_table[["z_mm", "y_mm", "x_mm"]])
    np.testing.assert_allclose(pred[:, i], v[2:])
    np.testing.assert_allclose(np.degrees(np.arccos(np.clip(abs(n[i, 0]), 0, 1))), a)
    np.savez_compressed(result / "paired_coordinates.npz", probe_id=i, zyx_mm=p[i], normal_zyx=n[i])
    for j, t in enumerate(["173402", "175702"]):
        u = np.load(source / "D7_raw" / (t + ".npz"))
        assert not u["exclude"][tuple(probes[i].T)].any()
        np.testing.assert_allclose(v[j], u["t_um"][i])
        # In the public release, registered masks and measured probes are the CT inputs.
        if not raw_scans:
            continue
        info = json.loads((source / ("D7_" + t + "_registration.json")).read_text())
        R, s, center = [np.asarray(info[k]) for k in ["R", "centered_phase", "center"]]
        volume = np.load(Q / (t + ".npy"), mmap_mode="r")
        coords = (p[i] - np.array([45 * 0.05 - 0.025, 185 * 0.02 - 0.005, 185 * 0.02 - 0.005]))[
            :, ::-1
        ]
        pix = ((coords - s) @ R / 0.02 + center)[:, ::-1]
        norm = (n[i, ::-1] @ R)[:, ::-1]
        np.testing.assert_allclose(walls(profile(volume, pix * 0.02, norm, 0.02), 3800), v[j])
    assert np.isfinite(v).all()
    med = np.median(v, axis=1)
    for name, delta in [("orientation", 0), ("relative_um", med)]:
        df = pd.read_csv(source / ("D7_" + name + ".csv"))
        estimates = []
        for j in range(9):
            sel = (a >= 10 * j) & (a < (10 * j + 10 if j < 8 else 91))
            assert sel.sum() == df.locations[j]
            np.testing.assert_allclose(
                np.median(v[:, sel], axis=1) - delta, df.loc[j, cols].values, atol=1e-6
            )

            estimates.append(np.median(v[:, sel], axis=1) - delta)
        df[cols] = np.asarray(estimates)
        df.to_csv(result / ("ct_" + name + ".csv"), index=False)

    with np.load(source / "D7_raw/paired_coordinates.npz") as reference, np.load(result / "paired_coordinates.npz") as measured:
        for k in reference.files:
            np.testing.assert_allclose(reference[k], measured[k])
    return dict(
        section_means=[s.mean() for s in scores],
        improved=int((scores[1] > scores[0]).sum()),
        locations=len(i),
        angle_bins=9,
        median_um=dict(zip(cols, med.tolist())),
    )
