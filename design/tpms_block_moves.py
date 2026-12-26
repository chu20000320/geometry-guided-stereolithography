"""Joint per-site printing-group change plus neighboring-site deletion.

Every call starts independently from all sites for its own material bin and
initial printing group. A temporary field increase is allowed when the
combined move lowers final over-cure within the under-cure budget.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from numba import njit
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from tpms_static_core import counts, full_dose, lattice_sites, optimize_layer as delete_from_all


@njit(cache=True)
def apply_change(dose, old_kernel, new_kernel, cy, cx):
    r = old_kernel.shape[0] // 2
    for dy in range(-r, r + 1):
        y = cy + dy
        if y < 0 or y >= dose.shape[0]:
            continue
        for dx in range(-r, r + 1):
            x = cx + dx
            if 0 <= x < dose.shape[1]:
                dose[y, x] += new_kernel[dy + r, dx + r] - old_kernel[dy + r, dx + r]


@njit(cache=True)
def pair_effect(dose, target, old_i, new_i, old_j, yi, xi, yj, xj):
    r = old_i.shape[0] // 2
    ymin = max(0, min(yi, yj) - r)
    ymax = min(dose.shape[0] - 1, max(yi, yj) + r)
    xmin = max(0, min(xi, xj) - r)
    xmax = min(dose.shape[1] - 1, max(xi, xj) + r)
    delta_over = 0
    delta_under = 0
    for y in range(ymin, ymax + 1):
        for x in range(xmin, xmax + 1):
            change = 0.0
            dyi, dxi = y - yi, x - xi
            if -r <= dyi <= r and -r <= dxi <= r:
                change += new_i[dyi + r, dxi + r] - old_i[dyi + r, dxi + r]
            dyj, dxj = y - yj, x - xj
            if -r <= dyj <= r and -r <= dxj <= r:
                change -= old_j[dyj + r, dxj + r]
            if change == 0.0:
                continue
            old_cured = dose[y, x] >= 1.0
            new_cured = dose[y, x] + change >= 1.0
            if target[y, x]:
                delta_under += int(not new_cured) - int(not old_cured)
            else:
                delta_over += int(new_cured) - int(old_cured)
    return delta_over, delta_under


def optimize_block_layer(
    target, cfg, kernels, start_group, max_under, proposals, seed, max_neighbors=6
):
    """Use a candidate-specific all-site start and bounded two-site moves."""
    sites = lattice_sites(target, cfg)
    dose0 = full_dose(target.shape, sites, kernels[start_group])
    dose, kept, before, after_delete, ok = delete_from_all(
        target, sites, kernels[start_group], max_under, dose0
    )
    if not ok:
        raise ValueError("uniform start exceeds under-cure limit")
    assigned = np.full(len(sites), -1, np.int8)
    assigned[kept] = start_group
    distance = ndi.distance_transform_edt(target)
    site_distance = distance[sites[:, 0], sites[:, 1]]
    radius = kernels.shape[1] // 2
    support = np.flatnonzero(kept & (site_distance >= 2) & (site_distance <= radius + 1))
    boundary = np.flatnonzero(kept & (site_distance <= radius + 1))
    if not len(support) or not len(boundary):
        return (
            dose,
            assigned,
            dict(
                before_over=before[0],
                before_under=before[1],
                after_delete_over=after_delete[0],
                after_delete_under=after_delete[1],
                final_over=after_delete[0],
                final_under=after_delete[1],
                attempted=0,
                accepted=0,
                restored_sites=0,
                after_delete_kept_sites=int(kept.sum()),
            ),
        )
    tree = cKDTree(sites[boundary].astype(np.float64))
    rng = np.random.default_rng(seed)
    indices = rng.choice(support, size=min(proposals, len(support)), replace=False)
    zero = np.zeros_like(kernels[0])
    current_over, current_under = after_delete
    attempted = accepted = 0
    for i in indices:
        if assigned[i] < 0:
            continue
        yi, xi = map(int, sites[i])
        neighbor_pos = tree.query_ball_point([yi, xi], 2 * radius + 1)
        neighbors = [
            int(boundary[j])
            for j in neighbor_pos
            if boundary[j] != i and assigned[boundary[j]] >= 0
        ]
        neighbors.sort(key=lambda j: (site_distance[j], np.sum((sites[j] - sites[i]) ** 2)))
        neighbors = neighbors[:max_neighbors]
        if not neighbors:
            continue
        old_group = int(assigned[i])
        best = None
        for new_group in range(len(kernels)):
            if new_group == old_group:
                continue
            for j in neighbors:
                yj, xj = map(int, sites[j])
                d_over, d_under = pair_effect(
                    dose,
                    target,
                    kernels[old_group],
                    kernels[new_group],
                    kernels[int(assigned[j])],
                    yi,
                    xi,
                    yj,
                    xj,
                )
                attempted += 1
                if current_under + d_under > max_under or d_over >= 0:
                    continue
                score = d_over + 5.0 * max(d_under, 0)
                if best is None or score < best[0]:
                    best = (score, j, new_group, d_over, d_under)
        if best is None:
            continue
        _, j, new_group, _, _ = best
        yj, xj = map(int, sites[j])
        old_j_group = int(assigned[j])
        apply_change(dose, kernels[old_group], kernels[new_group], yi, xi)
        apply_change(dose, kernels[old_j_group], zero, yj, xj)
        exact_over, exact_under = counts(dose, target)
        if exact_under > max_under or exact_over >= current_over:
            # Numerical threshold ties can differ from the local prediction.
            apply_change(dose, zero, kernels[old_j_group], yj, xj)
            apply_change(dose, kernels[new_group], kernels[old_group], yi, xi)
            continue
        assigned[i] = new_group
        assigned[j] = -1
        current_over, current_under = exact_over, exact_under
        accepted += 1
    # The joint stage must be able to undo a greedy site deletion. Relocate
    # a retained site's contribution to a previously removed site, choosing
    # any 100k printing group for the restored point. This makes the final
    # retained set independent of the deletion initializer's subset.
    removed = np.flatnonzero((assigned < 0) & (site_distance <= radius + 1))
    restored = 0
    if len(removed):
        live = np.flatnonzero((assigned >= 0) & (site_distance <= radius + 1))
        live_tree = cKDTree(sites[live].astype(np.float64))
        restore_order = rng.choice(removed, size=min(proposals, len(removed)), replace=False)
        for i in restore_order:
            yi, xi = map(int, sites[i])
            neighbor_pos = live_tree.query_ball_point([yi, xi], 2 * radius + 1)
            neighbors = [int(live[j]) for j in neighbor_pos if assigned[live[j]] >= 0]
            neighbors.sort(key=lambda j: (site_distance[j], np.sum((sites[j] - sites[i]) ** 2)))
            neighbors = neighbors[:max_neighbors]
            best = None
            for new_group in range(len(kernels)):
                for j in neighbors:
                    yj, xj = map(int, sites[j])
                    d_over, d_under = pair_effect(
                        dose,
                        target,
                        zero,
                        kernels[new_group],
                        kernels[int(assigned[j])],
                        yi,
                        xi,
                        yj,
                        xj,
                    )
                    attempted += 1
                    if current_under + d_under > max_under or d_over >= 0:
                        continue
                    score = d_over + 5.0 * max(d_under, 0)
                    if best is None or score < best[0]:
                        best = (score, j, new_group)
            if best is None:
                continue
            _, j, new_group = best
            yj, xj = map(int, sites[j])
            old_j_group = int(assigned[j])
            apply_change(dose, zero, kernels[new_group], yi, xi)
            apply_change(dose, kernels[old_j_group], zero, yj, xj)
            exact_over, exact_under = counts(dose, target)
            if exact_under > max_under or exact_over >= current_over:
                apply_change(dose, zero, kernels[old_j_group], yj, xj)
                apply_change(dose, kernels[new_group], zero, yi, xi)
                continue
            assigned[i] = new_group
            assigned[j] = -1
            current_over, current_under = exact_over, exact_under
            accepted += 1
            restored += 1
    final = counts(dose, target)
    if final[1] > max_under or final[0] > after_delete[0]:
        raise AssertionError("block optimization violated feasibility")
    return (
        dose,
        assigned,
        dict(
            before_over=before[0],
            before_under=before[1],
            after_delete_over=after_delete[0],
            after_delete_under=after_delete[1],
            final_over=final[0],
            final_under=final[1],
            attempted=attempted,
            accepted=accepted,
            restored_sites=restored,
            after_delete_kept_sites=int(kept.sum()),
            kept_groups={
                str(k): int(v) for k, v in Counter(assigned[assigned >= 0].tolist()).items()
            },
        ),
    )
