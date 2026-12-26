# Numerical validation

The reference was generated with a separate 64-bit Windows Python 3.8.10 environment containing the packages in requirements-windows-py38.txt. The runner used isolated mode with assertion checks enabled. Network services and model weights were not used in this run.

The core run uses ten public data archives. Its eight numerical sections are compared to the corresponding sections in expected_metrics.json. The two extended audits (fields and training_data) require the original arrays and are excluded from the core comparison. The CT comparison starts with registered regions and measured probes.

Run these commands from the repository with the numerical environment active.

```powershell
python -I -B tests/test_core.py
python -I -B tests/test_domain.py
python -I -B reproduce.py --data ../Zenodo --out ../results --mode core
python -I -B tests/check_release.py --data ../Zenodo --results ../results
```

The first two tests check thresholding, group order, geometry, dose addition, cached input identity, inward rounding, range rejection and feasible-set intersections. The core command performs the last check automatically. To repeat it separately, use the final command above. The check verifies the figure map, archive member names, byte counts and digests. It also compares the newly computed metrics with expected_metrics.json, the output of the reference run. Each analysis module checks the underlying study records before writing metrics. The metrics file is used only for regression testing.

| Quantity | Reference |
|---|---:|
| Indexed single-line simulations | 100,000 |
| Eligible training pairs / validation pairs | 79,994 / 9,959 |
| Matched test targets | 2,048 |
| Subsets of the gyroid contour set | 2,047 |
| Predicted feasible grid points for C2, C8, C2 and C8, all contours | 314, 107, 78, 53 |
| Passing held-out reconstructions for singles and pairs | 97/110 and 495/495 |
| First-ranked mean IoU after aggregation and joint search | 0.962400 and 0.981437 |
| Selected rank for gyroid, Diamond and channel | 3, 3, 2 |
| Whole-part overcuring in that order (%) | 2.571415, 3.360153, 0.000827 |
| Whole-part undercuring in that order (%) | 0.149125, 0.147965, 0.126572 |
| Layer records including designs and controls | 2,880 |
| Matched CT sections with increased overlap | 60/60 |
| Paired wall locations | 13,440 |
| Five-state direct and agent-configured macro F1 | 0.618369 and 0.637762 |

The two methods in Fig. 5e each use 1,024 SDF evaluations per task. The aggregate comparison spends 128 on local proposals and 896 on 56 shared materials. Direct joint search evaluates 64 shared materials. The geometry-specific FC+FD searches allocate 176, 208 and 224 evaluations to local proposals, respectively. The remaining budget covers 53, 51 and 50 shared trials.

The optional design/verify_layouts.py command compares independent optimizations with the archived D5 site maps. Its results are separate from the forward replay. The comparison uses exact assignment equality, including indices of skipped sites.

The supplementary architecture and approximate-field screens include summary-only records where per-example data were unavailable in the supplement. Code for the original internal agent service, private checkpoints, credentials and instrument control is excluded. The reviewed agent decisions are sufficient to reproduce the numerical workflow from the saved proposals.
