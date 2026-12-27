# Numerical reference for version 2.0.0

The core run regenerates metrics.json and replay_totals.csv. The expected files in
this directory were exported from the isolated CPU run and are read only by the
separate release check. The numerical routines compare against source records as
they run, including each predicted boundary query, each retained assignment and
each replayed binary layer. A row labelled full in the totals is the selected
candidate. Other retained assignments are labelled by their original search rank.

| Geometry | Selected rank | Overcuring (%) | Undercuring (%) |
|---|---:|---:|---:|
| Gyroid | 1 | 2.517015 | 0.149094 |
| Diamond | 1 | 3.163224 | 0.163782 |
| Microchannel | 2 | 0.000899 | 0.132422 |

The 66 two-contour subsets give 660 held-out comparisons. All 660 meet the
overlap threshold. The eight equal-budget tasks are separate from these subsets.
The paired micro-CT analysis uses two specimens and 60 matched planes.
