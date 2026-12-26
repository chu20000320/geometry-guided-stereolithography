# Geometry-guided inverse design of materials and processing conditions for ceramic stereolithography

Chuhang Hong, Zhong Yang and Guohui Li

This repository reproduces the reported numerical analyses from archived simulation, measurement and prediction data. The main command runs offline. It requires neither a model checkpoint nor an external service. The Zenodo directory is a separate data deposit prepared for this code.

## Run the numerical analysis

Keep the archives intact. Place GitHub and Zenodo in the same parent directory. From GitHub, run these commands with 64-bit Python 3.8.10 on Windows.

```powershell
python -m venv ../verify
../verify/Scripts/python.exe -m pip install -r requirements.txt
../verify/Scripts/python.exe -I -B tests/test_core.py
../verify/Scripts/python.exe -I -B reproduce.py --data ../Zenodo --out ../results --mode all --check-files
```

Use an empty output directory for each run. Leave Python assertions enabled. Allow 5 GB of temporary space in addition to the release data. The reference environment uses the pinned image-processing libraries for reproducible surface sampling. The optional REPLAY_WORKERS environment variable controls concurrent layer workers. Its default is 3.

| Mode | Work performed |
|---|---|
| summary | Calibration, training controls, material screening, blind searches, candidate ranking, forward overlap, volume counts, channel connectivity and LPBF scores |
| replay | Summary and local dose accumulation for all eight arms on 120 layers of each of three parts |
| ct | Summary, twelve volume digests, registered sections and thickness sampling on two prints |
| fields | Summary, single-line fields, binary masks, teacher features and LPBF mask checks |
| all | All stages above |

Summary reads the ten D1–D9 archives. The integrity flag additionally reads every file listed in SHA256SUMS. The CT and field modes use the respective large files listed in DATA.md.

## Navigate the study

[Figure map](figure_map.csv) lists each main panel, 19 supplementary figures and 27 supplementary tables. [Data dictionary](DATA.md) defines units, indices and provenance. [Member index](file_index.csv) records individual files inside the ten D archives. The archives include source records for visual examples and secondary comparisons. The scripts reproduce numerical analyses. They do not typeset the multi-panel artwork.

- Fig. 1e illustrates dose addition on an independent layer. Fig. 2 describes model development and inverse design.
- Fig. 3 compares experimental dimensions and simulation results. The reference uses 24 plotted conditions and 28 in the full comparison.
- Fig. 4 separates the value of measured field descriptors from their prediction using contour pairs. The objective comparison uses 512 held-out material sources with four targets each, three training seeds and paired bootstrap intervals.
- Fig. 5c uses cell centres on a 201 by 201 grid. Fig. 5d selects a material on a 101 by 101 grid for each of 2,047 subsets. Only after the material is fixed do the held-out contours enter the choice of printing group. Fig. 5e uses two independently budgeted searches, each with 1,024 boundary evaluations per task.
- Figs. 5f and 6 use frozen FC+FD proposals and reviewed agent plans. The design material, original powers, beam settings and assignment maps are withheld at inversion. Each trial material is shared by the contours of one geometry. The search enumerates 16 printing groups per contour. It retains four assignments in order of mean signed-distance error. The independent forward fields determine local overlap. Among candidates with every IoU at least 0.95 and whole-part undercuring at most 0.30%, the workflow selects the one with least overcuring. The 0.15% per-layer limit applies to layout design.
- Fig. 6 includes two previously printed gyroids. The CT analysis uses archived registrations. The twelve scans are separately indexed. Supplementary Figs. S18 and S19 cover LPBF.

## What comes from the frozen models

The runner starts at saved predictions for the descriptor and material networks, the CatBoost proposals, dense screening grids and LPBF classifiers. For the three part searches and sixteen comparison runs, every signed-distance query is reconstructed and checked against its archived input before the corresponding field is returned. Changing a query causes the replay to fail. The runner recomputes all rankings and acceptance decisions. Recorded agent exchanges document the reviewed policy. No new language-model responses are generated.

Forward checks start at stored Monte Carlo responses. The runner superposes these responses at individual sites and compares the binary masks to the archived volumes. The CT measurements are independent of the search. The runner does not operate a printer or infer arbitrary new targets without trained models.

Results include metrics.json, material.csv, held_out.csv, equal_budget.csv, per-geometry search records, selection.json, all_groups.csv, recomputed_layers.csv and paired_coordinates.npz.

## Additional reproducibility checks

The full replay uses stored, independently optimized site assignments. To re-optimize all nine design controls over all 120 layers and compare every assignment, use the numerical environment.

```powershell
../verify/Scripts/python.exe -I -B design/verify_layouts.py --data ../Zenodo --workers 4
../verify/Scripts/python.exe -I -B design/layout.py --data ../Zenodo --geometry diamond --arm pair --layer 8
```

For optional training or photon simulation, install requirements-training.txt separately in Python 3.10 with an appropriate CUDA build. Choose new private working directories outside the repository.

```powershell
python -I training/train_material.py --data ../Zenodo --work ../private_material --device cuda
python -I training/train_lpbf.py --data ../Zenodo --work ../private_lpbf --device cuda
python -I design/monte_carlo.py --data ../Zenodo --batch 0 --out ../optical_check --check
```

The material program fits the four Fig. 4d objectives from frozen model features. The LPBF program trains the paired five-state models. The three-class study is reproduced from saved folds. Training all upstream feature extractors, repeating architecture screens and regenerating experimental scans are outside the offline test. New training runs can write private model files. Keep them separate from both release directories.

The optional training/export_responses.py accepts a user-supplied SDF tensor state dictionary and a new output path. The published cache already contains the responses used in the numerical test. See the LPBF attribution file in the data deposit for third-party provenance.


## Licensing and attribution

The research software in this repository is licensed under the [Apache License 2.0](LICENSE).
The accompanying research data are distributed separately under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The LPBF data derive from [Ioan-Daniel Crăciun's sph_dataset](https://doi.org/10.57967/hf/8694), Technical University of Munich, under CC BY 4.0.
The data archive includes the source revision, transformations and attribution in `LPBF_ATTRIBUTION.md`.
Please retain the original attribution when reusing the derived data.
