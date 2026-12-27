# Geometry-guided inverse design of materials and processing conditions for ceramic stereolithography

Chuhang Hong, Zhong Yang and Guohui Li

[Supporting data, version 2.0.0](https://doi.org/10.5281/zenodo.25682656) · [Archived code, version 2.0.0](https://doi.org/10.5281/zenodo.25682762)

Reproduce the main numerical results and supporting analyses offline on a CPU.
The ten archives (643,518,891 bytes after joining parts) contain measured data,
simulation records, predictions and model response caches. The public run requires
no GPU, weights or language-model service.

## Run the analysis

1. Place all data files in a folder called Zenodo next to the code folder.
   If using Download all, unpack the outer download once. Keep numbered parts
   and inner ZIP files intact. Leave the original names unchanged.
2. Open PowerShell in the code folder. The reference run used Windows and 64-bit
   Python 3.8.10. Allow 5 GB of free disk space. Use an empty results directory.
3. Run these commands with Python assertions enabled.

~~~powershell
python -m venv ../verify
../verify/Scripts/python.exe -m pip install -r requirements.txt
../verify/Scripts/python.exe -B -m unittest discover -s tests
../verify/Scripts/python.exe -I -B reproduce.py --data ../Zenodo --out ../results
../verify/Scripts/python.exe -I -B tests/check_release.py --data ../Zenodo --results ../results
~~~

The runner reassembles split archives in temporary storage, verifies their SHA-256 digests
and extracts the data. A successful full run ends with **Verified core**. The last command
checks the 339 individual archive members, references and [expected metrics](validation/README.md).
For a shorter run, add --mode summary to reproduce.py and omit the last command.
This skips site-level reconstruction. Both modes produce metrics.json.

## Locate a result

- [Figure map](figure_map.csv), [supplementary figures](figure_source_index.csv),
  [supplementary tables](table_source_index.csv), [archive members](file_index.csv)
  and [data dictionary](DATA.md) link panels and tables to the numerical records.
- Figs. 1–4 cover the dose example, calibration at 28 conditions (24 plotted),
  simulation index, descriptor tests and material inference. The objective comparison
  uses 2,048 targets from 512 held-out sources. See formulations.csv and material.csv.
- Fig. 5 starts with approximate material bins from training samples. The code
  reconstructs the pool of 57 response libraries and ranks them using recorded
  screening results on nine layers per geometry. The selected layouts define
  twelve local contours per part. At inversion the material is continuous within
  the training bounds, with a single common pair per part. Power and spot size
  are unknown. Each contour is evaluated under sixteen discrete settings.
- The grid analysis covers 4,095 nonempty gyroid subsets. In feasibility.csv
  the single-contour percentage is an unweighted mean over twelve separate masks.
  The twelve-contour percentage refers to the intersection. In held_out.csv the
  material is selected before the omitted contours are matched. The separate
  comparison in equal_budget.csv uses 1,024 boundary evaluations per method per task.
- Figs. 5–6 use four ranked assignments for each geometry. The layout constraint
  allows 0.15% undercuring per layer. Candidate selection requires at least 0.95
  intersection over union for every contour and at most 0.30% undercuring by
  target volume. The eligible assignment with the least overcuring is selected.
  See selection.json, recomputed_layers.csv and replay_totals.csv.
- The core run accumulates the local doses at the archived sites and checks
  2,520 binary layers against stored reconstructions. CT sections and wall
  thickness profiles come from two registered specimens. The 60 sections and
  13,440 probe locations are spatial measurements within this pair.
  Five-state and three-class LPBF evaluations use separate prediction files.

## Reproduction scope

The runner uses archived descriptor and material predictions, grid responses,
Monte Carlo fields, registered CT data, agent decisions and LPBF predictions.
It checks the query inputs before reusing signed-distance predictions for the
three searches and the eight paired tasks. The scripts recompute the rankings,
acceptance decisions, dose superposition, geometry errors and classification
scores. Some supplementary screens are available as summary tables.

Training scripts are provided for reference and require additional inputs.
Full training fields, native CT scans, training features, complete LPBF
images and model weights are outside the public release. The caches apply
to the documented queries. New geometries require new model responses.

To re-optimize a single layout independently, or optionally run all 1,080
layout checks, use the following commands. The three arm names are S01, pair
and full. The geometry identifiers are gyroid, diamond and channel2.

~~~powershell
../verify/Scripts/python.exe -I -B design/layout.py --data ../Zenodo --geometry diamond --arm pair --layer 8
../verify/Scripts/python.exe -I -B design/verify_layouts.py --data ../Zenodo --workers 3
~~~

## Licensing and attribution

The research software in this repository is licensed under the [Apache License 2.0](LICENSE).
The accompanying research data are distributed separately under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The LPBF data derive from [Ioan-Daniel Crăciun's sph_dataset](https://doi.org/10.57967/hf/8694), Technical University of Munich, under CC BY 4.0.
The data archive includes the source revision, transformations and attribution in `source/D9_LPBF_ATTRIBUTION.md` inside `D9_LPBF.zip`.
Please retain the original attribution when reusing the derived data.
