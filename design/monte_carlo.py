from __future__ import annotations
from pathlib import Path
import argparse, io, json, time, zipfile
import numpy as np
import pandas as pd
import torch

ROULETTE_W = 0.10
ROULETTE_SURVIVE = 0.10
_MIE_TABLE = None


def _ensure_mie_table():
    assert _MIE_TABLE is not None


N_PARTICLE_1 = 1.78
N_PARTICLE_2 = 1.643
LAMBDA_NM = 405.0

PARTICLE_TYPE1 = {
    "r_mean": 2000.0,
    "r_sigma": 873.3,
    "n_index": N_PARTICLE_1,
    "material": "alpha-Al2O3",
}
PARTICLE_TYPE2 = {
    "r_mean": 5785.0,
    "r_sigma": 2974.0,
    "n_index": N_PARTICLE_2,
    "material": "beta-Ca3(PO4)2",
}

IMG_H, IMG_W = 200, 300
# 2.0 μm/px -> 窗口 深度 400 μm × 横向 600 μm。
# 两材料(Al2O3+β-TCP)设计下最大固化深度约 363 μm(折射率匹配 + mu_a 最小配方),
# 所以从 1.5 μm/300 μm 扩到 2.0 μm/400 μm; 保持 200×300 图像形状不变。
DZ_UM, DX_UM = 2.0, 2.0
N_R = 150  # 径向半宽 300 μm

# ---------------------------------------------------------------- 吸收系数
# TPO 2 wt%, eps(405) ≈ 150 L/(mol·cm) -> PI 项; 叠加 OPPEA 芳香吸收尾。
# 三个配方名下的值: 升高 2.147 / 基准 2.000 / 降低 1.720 /mm
# (以与真实实验 18 个观测拟合自洽的 2.0/mm 为基准锚定)
# 数据集是连续采样 n_resin、无离散配方, 所以写成 n_resin 的连续函数。
_MU_A_N0, _MU_A_A0, _MU_A_SLOPE = 1.5155, 1.720, 3.707
MU_A_MIN, MU_A_MAX = 1.50, 2.80


def mu_a_of(n_resin: float) -> float:
    """由树脂折射率给出吸收系数 (1/mm)。"""
    v = _MU_A_A0 + _MU_A_SLOPE * (float(n_resin) - _MU_A_N0)
    return float(np.clip(v, MU_A_MIN, MU_A_MAX))


# 剂量标定: E/Ec = E0_REF * (P / 60), 由真实实验工作曲线反解
E0_REF = 2.948
P_REF = 60.0


def mc_batch(
    cases: list[dict],
    n_photons: int = 1_000_000,
    *,
    dz_um: float = 1.0,
    dr_um: float = 1.0,
    n_z: int = 200,
    n_r: int = 150,
    max_steps: int = 500,
    seed: int = 0,
    device: str = "cuda",
    roulette: bool = True,
    compact: bool = False,
) -> dict:
    """返回 dose (C, n_z, n_r), 以及 bin 中心坐标。

    cases 每项需含: mu_s (1/mm), mu_a (1/mm), g, w_sd_um (光子初始横向 SD, = w_e2/2)
    """
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    C = len(cases)

    mu_s = torch.tensor([c["mu_s"] / 1000.0 for c in cases], dtype=torch.float32, device=dev)
    mu_a = torch.tensor([c["mu_a"] / 1000.0 for c in cases], dtype=torch.float32, device=dev)
    g = torch.tensor([c["g"] for c in cases], dtype=torch.float32, device=dev)
    wsd = torch.tensor([c["w_sd_um"] for c in cases], dtype=torch.float32, device=dev)
    mu_t = (mu_s + mu_a).clamp_min(1e-9)
    absorb_frac = mu_a / mu_t

    z_max = n_z * dz_um
    r_max = n_r * dr_um

    # 每光子所属 case
    cid = torch.arange(C, device=dev).repeat_interleave(n_photons)
    x = torch.randn(C * n_photons, device=dev) * wsd.repeat_interleave(n_photons)
    y = torch.randn(C * n_photons, device=dev) * wsd.repeat_interleave(n_photons)
    z = torch.zeros(C * n_photons, device=dev)
    ux = torch.zeros_like(x)
    uy = torch.zeros_like(x)
    uz = torch.ones_like(x)
    w = torch.ones_like(x)

    mt_p = mu_t.repeat_interleave(n_photons)
    af_p = absorb_frac.repeat_interleave(n_photons)
    g_p = g.repeat_interleave(n_photons)

    acc = torch.zeros(C * n_z * n_r, device=dev)
    base = cid * (n_z * n_r)

    def deposit(px, py, pz, ww):
        m = ww > 0
        if not bool(m.any()):
            return
        rr = torch.hypot(px[m], py[m])
        ri = (rr / dr_um).long().clamp_(0, n_r - 1)
        zi = (pz[m] / dz_um).long()
        ok = (zi >= 0) & (zi < n_z)
        if not bool(ok.any()):
            return
        idx = base[m][ok] + zi[ok] * n_r + ri[ok]
        acc.index_add_(0, idx, ww[m][ok])

    n_steps = 0
    for _ in range(max_steps):
        n_steps += 1
        s = -torch.log(torch.rand_like(w).clamp_min(1e-12)) / mt_p
        x = x + ux * s
        y = y + uy * s
        z = z + uz * s

        ab = w * af_p
        deposit(x, y, z, ab)
        w = w - ab

        # 出界 / 吸收殆尽 -> 权重清零(不压缩)
        out = (z > z_max) | (z < 0) | (torch.hypot(x, y) > r_max) | (w <= 1e-6)
        w = torch.where(out, torch.zeros_like(w), w)

        if roulette:
            low = (w > 0) & (w < ROULETTE_W)
            if bool(low.any()):
                surv = torch.rand_like(w) < ROULETTE_SURVIVE
                w = torch.where(
                    low & ~surv,
                    torch.zeros_like(w),
                    torch.where(low & surv, w / ROULETTE_SURVIVE, w),
                )
        if not bool((w > 0).any()):
            break

        # HG 散射
        u = torch.rand_like(w)
        den = (1 - g_p + 2 * g_p * u).clamp_min(1e-9)
        t = (1 - g_p * g_p) / den
        ct = ((1 + g_p * g_p - t * t) / (2 * g_p).clamp_min(1e-9)).clamp(-1, 1)
        ct = torch.where(g_p.abs() < 1e-8, 2 * u - 1, ct)
        st = torch.sqrt((1 - ct * ct).clamp_min(0))
        phi = 2 * np.pi * torch.rand_like(w)

        degen = uz.abs() > 0.999
        px_ = torch.where(degen, torch.ones_like(uz), -uy)
        py_ = torch.where(degen, torch.zeros_like(uz), ux)
        pz_ = torch.zeros_like(uz)
        pn = torch.sqrt(px_ * px_ + py_ * py_ + pz_ * pz_).clamp_min(1e-12)
        px_, py_, pz_ = px_ / pn, py_ / pn, pz_ / pn
        qx = uy * pz_ - uz * py_
        qy = uz * px_ - ux * pz_
        qz = ux * py_ - uy * px_
        cph, sph = torch.cos(phi), torch.sin(phi)
        nx = st * cph * px_ + st * sph * qx + ct * ux
        ny = st * cph * py_ + st * sph * qy + ct * uy
        nz2 = st * cph * pz_ + st * sph * qz + ct * uz
        nn = torch.sqrt(nx * nx + ny * ny + nz2 * nz2).clamp_min(1e-12)
        ux, uy, uz = nx / nn, ny / nn, nz2 / nn

    dose = acc.reshape(C, n_z, n_r).double().cpu().numpy()
    # 归一化: 每 case 每光子的沉积权重总和 = 吸收分数; 转成"单位面积密度"
    edges_r = np.arange(n_r + 1) * dr_um
    ring = np.pi * (edges_r[1:] ** 2 - edges_r[:-1] ** 2) * dz_um
    dose = dose / np.maximum(ring[None, None, :], 1e-12) / n_photons
    return {
        "dose": dose,
        "z_um": (np.arange(n_z) + 0.5) * dz_um,
        "r_um": (np.arange(n_r) + 0.5) * dr_um,
        "n_steps": n_steps,
        "n_photons": n_photons,
        "C": C,
    }


def bimodal_mie(n_resin: float, area_ratio: float, phi: float = 0.45) -> dict:
    """由 (树脂折射率, type1 面积比) 给出混合 mu_s / g / mu_s'。

    area_ratio a = 类型1 的投影面积占总量之比。
    由 a/(1-a) = n1 r1^2 / (n2 r2^2) 得体积分数比 phi1/phi2 = (a/(1-a)) * (r2/r1)。
    """
    _ensure_mie_table()
    r1 = PARTICLE_TYPE1["r_mean"]
    r2 = PARTICLE_TYPE2["r_mean"]
    a = float(np.clip(area_ratio, 0.0, 1.0))
    if a <= 0:
        v1, v2 = 0.0, 1.0
    elif a >= 1:
        v1, v2 = 1.0, 0.0
    else:
        ratio = (a / (1 - a)) * (r2 / r1)  # phi1/phi2
        v1 = ratio / (1 + ratio)
        v2 = 1 - v1

    nr = float(np.clip(n_resin, _N_GRID[0], _N_GRID[-1]))
    q1 = float(np.interp(nr, _N_GRID, _MIE_TABLE["q1"]))
    g1 = float(np.interp(nr, _N_GRID, _MIE_TABLE["g1"]))
    q2 = float(np.interp(nr, _N_GRID, _MIE_TABLE["q2"]))
    g2 = float(np.interp(nr, _N_GRID, _MIE_TABLE["g2"]))

    out = {}
    mus_tot = 0.0
    gnum = 0.0
    for tag, v, q, g, r in (("1", v1, q1, g1, r1), ("2", v2, q2, g2, r2)):
        if v <= 0:
            out[tag] = {"mu_s": 0.0, "g": g, "Q": q}
            continue
        n_dens = (phi * v) / (4 / 3 * np.pi * r**3)  # 1/μm^3
        mu_s = n_dens * q * np.pi * r**2 * 1e6  # 1/mm
        out[tag] = {"mu_s": mu_s, "g": g, "Q": q, "n_dens": n_dens}
        mus_tot += mu_s
        gnum += mu_s * g
    g_mix = gnum / max(mus_tot, 1e-12)
    return {
        "mu_s": mus_tot,
        "g": g_mix,
        "mu_s_prime": mus_tot * (1 - g_mix),
        "l_star_um": 1e3 / max(mus_tot * (1 - g_mix), 1e-12),
        "phi_type1": v1,
        "phi_type2": v2,
        "parts": out,
    }


def dose_to_image(
    dose_zr: np.ndarray,
    r_um: np.ndarray,
    z_um: np.ndarray,
    surface_dose: float,
    x_off_um: float = 0.0,
) -> np.ndarray:
    """(z, r) 径向剂量 -> (z, x) 二维场, 单位 E/Ec。轴对称精确重建。

    x_off_um: 横向偏移(模拟真实设备的光束对准误差)。纯轴对称会让
    centroid_x 恒等于中心, 该列就没有信息量; 加一个小偏移既真实又让它可用。
    """
    img = np.zeros((IMG_H, IMG_W), dtype=np.float32)
    x = (np.arange(IMG_W) - (IMG_W - 1) / 2.0) * DX_UM - x_off_um
    dr = r_um[1] - r_um[0]
    ridx = np.clip(np.round(np.abs(x) / dr).astype(int), 0, len(r_um) - 1)
    nz = min(IMG_H, dose_zr.shape[0])
    ref = dose_zr[0, 0]
    if ref <= 0:
        return img
    prof = dose_zr[:nz] / ref * surface_dose
    img[:nz, :] = prof[:, ridx]
    zt = z_um[:nz]
    if nz < IMG_H:
        for j in range(IMG_W):
            img[nz:, j] = np.interp(
                np.arange(nz, IMG_H) * DZ_UM, zt, prof[:, j], left=prof[0, j], right=0.0
            )
    return img


def geometry_from_dose(img: np.ndarray, thr: float = 1.0) -> np.ndarray:
    """固化 = E/Ec >= thr。像素尺度已知 -> 深度/宽度直接是 μm。

    注意: 这里**不能**用 binary_closing。zero-padding 的边界会让顶行(表面)
    被腐蚀掉 —— 实测所有样本的固化区首行都从 0 变成 1, 即 1.5 μm 的系统偏移。
    剂量场本身光滑, 用 fill_holes 去掉内部小孔即可, 且保持边界不变。
    """
    import scipy.ndimage as ndi

    b = np.asarray(img) >= thr
    b = ndi.binary_fill_holes(b)
    lab, n = ndi.label(b)
    if n > 1:
        sizes = ndi.sum(b, lab, range(1, n + 1))
        b = lab == (int(np.argmax(sizes)) + 1)
    # 去掉与表面(z=0)不相连的部分: 固化必须从表面开始
    lab2, n2 = ndi.label(b)
    if n2 > 0:
        surf_labels = set(np.unique(lab2[0][lab2[0] > 0]).tolist())
        if surf_labels:
            b = np.isin(lab2, list(surf_labels))
    return b.astype(bool)


def smooth_surface_reference(raw: np.ndarray, dz_um: float, dr_um: float) -> float:
    """Estimate on-axis surface dose by a local log-dose z/r^2 fit.

    Exclude the first voxel so its shot noise cannot dominate the fit.
    """
    nz, nr = 6, 6
    zz, rr = np.meshgrid(np.arange(nz) * dz_um, np.arange(nr) * dr_um, indexing="ij")
    values = np.asarray(raw[:nz, :nr], dtype=np.float64)
    valid = (values > 0) & np.isfinite(values)
    valid[0, 0] = False
    design = np.column_stack([np.ones(valid.sum()), zz[valid], rr[valid] ** 2])
    coefficients = np.linalg.lstsq(design, np.log(values[valid]), rcond=None)[0]
    return float(np.exp(coefficients[0]))


def batch(data, batch_id, out, check):
    global _MIE_TABLE, _N_GRID
    with zipfile.ZipFile(data / "D2_simulation.zip") as z:
        table = np.load(io.BytesIO(z.read("optics/mie_table.npz")))
        _MIE_TABLE = {k: table[k] for k in ["q1", "g1", "q2", "g2"]}
        _N_GRID = table["n_grid"]
        df = pd.read_csv(z.open("optics/labels.csv"))
    rows = df[df.batch_id == batch_id].sort_values("batch_row")
    assert len(rows) == 8 and rows.mc_seeds.nunique() == 1
    seeds = json.loads(rows.mc_seeds.iloc[0])
    cases = []
    for row in rows.itertuples():
        coeff = bimodal_mie(row.n_resin, row.type1_ratio)
        cases.append(
            dict(
                mu_s=coeff["mu_s"],
                mu_a=mu_a_of(row.n_resin),
                g=coeff["g"],
                w_sd_um=row.beam_width / 1000.0 * 3.0,
            )
        )
    if check:
        print("Inputs OK", len(cases), len(seeds))
        return
    out.mkdir(exist_ok=False, parents=True)
    total = None
    for j, seed in enumerate(seeds):
        run = mc_batch(
            cases,
            n_photons=int(rows.n_photons_per_seed.iloc[0]),
            dz_um=DZ_UM,
            dr_um=DX_UM,
            n_z=IMG_H,
            n_r=N_R,
            max_steps=500,
            seed=seed,
        )
        total = run["dose"].copy() if j == 0 else total + run["dose"]
    for row, raw in zip(rows.itertuples(), total / len(seeds)):
        ref = smooth_surface_reference(raw, DZ_UM, DX_UM)
        surface = E0_REF * row.laser_power / P_REF * float(raw[0, 0]) / ref
        dose = dose_to_image(
            raw,
            (np.arange(N_R) + 0.5) * DX_UM,
            (np.arange(IMG_H) + 0.5) * DZ_UM,
            surface,
            x_off_um=row.x_offset_um,
        )
        np.savez_compressed(
            out / (row.sample_id + ".npz"), dose=dose, mask=geometry_from_dose(dose)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    batch(args.data, args.batch, args.out, args.check)
