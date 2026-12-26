# Geometry-guided inverse design of materials and processing conditions for ceramic stereolithography

Chuhang Hong, Zhong Yang and Guohui Li

This repository reproduces the main numerical results of the article and Supplementary Information from ten core data archives (627,261,023 bytes). The analysis runs offline on a CPU using measured data, saved predictions and simulated responses. No account, GPU, model weights or external API is needed for the analysis.

## Quick start

1. Download the [core dataset on Zenodo](https://zenodo.org/records/25663224). Place all 87 files in one writable folder named `Zenodo` next to the code folder. If using **Download all**, extract the outer download once. Leave the inner ZIPs and numbered parts intact. If the ten complete ZIPs are already available, those alone also work.
2. Open PowerShell in the code folder containing `reproduce.py`. The tested environment is 64-bit Python 3.8.10 on Windows. Install the pinned libraries once. Allow 5 GB of free space for assembly and analysis.
3. Use a new output directory and leave Python assertions enabled.

```powershell
python -m venv ../verify
../verify/Scripts/python.exe -m pip install -r requirements.txt
../verify/Scripts/python.exe -I -B tests/test_core.py
../verify/Scripts/python.exe -I -B tests/test_domain.py
../verify/Scripts/python.exe -I -B reproduce.py --data ../Zenodo --out ../results --mode core
```

The default `core` mode assembles the numbered parts, checks all ten SHA-256 digests, computes the results and verifies the numerical outputs and source mappings. A successful run ends with `Completed core`. [Validation](validation/README.md) lists the reference results. [core_files.json](core_files.json) maps each ZIP to its parts, sizes and checksums.

| Public mode | Analysis |
|---|---|
| `summary` | Calibration, material inference, contour subsets, joint searches, candidate selection, volume counts, channel connectivity and LPBF classification scores |
| `replay` | Summary plus site-level dose accumulation for eight conditions across 120 layers of each geometry |
| `core` | Both analyses, example field checks, registered CT sections, wall-thickness statistics and validation against the numerical reference |

The optional `REPLAY_WORKERS` environment variable controls concurrency. The default is three workers.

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

## Outputs and scope

The main output is `metrics.json`. Per-experiment tables include `material.csv`, `held_out.csv`, `equal_budget.csv`, `selection.json`, `recomputed_layers.csv`, `ct_sections.csv`, `ct_orientation.csv` and `ct_relative_um.csv`. Five- and three-class predictions are written to separate CSV files.

The 100,000-sample index supports the reported dimension and split analyses. Only selected dose-field examples are included. Registered regions for two printed specimens and archived probe measurements support the 60-section comparison and the 13,440 paired locations. The core run recomputes simulated thickness and measured thickness summaries. It starts after CT registration and measurement of the printed walls.

The full single-line fields, raw CT scans, training features, full LPBF mask collection and model weights are outside this deposit. The extended modes `ct`, `fields` and `all` and the scripts under `training/` require additional inputs. The public workflow does not require these modes. Some supplementary architecture screens are provided as published summary tables.

## Optional layout checks

These commands use the same ten archives after the core run. The first independently optimizes the 1,080 control layouts. The second examines a single layer.

```powershell
../verify/Scripts/python.exe -I -B design/verify_layouts.py --data ../Zenodo --workers 4
../verify/Scripts/python.exe -I -B design/layout.py --data ../Zenodo --geometry diamond --arm pair --layer 8
```

## Licensing and attribution

The research software in this repository is licensed under the [Apache License 2.0](LICENSE).
The accompanying research data are distributed separately under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The LPBF data derive from [Ioan-Daniel Crăciun's sph_dataset](https://doi.org/10.57967/hf/8694), Technical University of Munich, under CC BY 4.0.
The data archive includes the source revision, transformations and attribution in `source/D9_LPBF_ATTRIBUTION.md` inside `D9_LPBF.zip`.
Please retain the original attribution when reusing the derived data.
