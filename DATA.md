# Supplementary source data

Use figure_source_index.csv and table_source_index.csv for the supplementary panels and tables. main_figure_sources.csv maps main Figures 5 and 6. The code repository includes file_index.csv with archive member sizes and hashes. The source and file columns of the panel and table indices are relative to source/ in the archives. The additional_source column records provenance, including original sources outside this deposit. The core deposit excludes full simulation fields and native CT scans. Data here include the source records, numerical predictions, measured values and arrays used for this supplement.

## Training objectives in main Fig. 4d

| Archive code | Figure label | Training objective | Forward consistency weight | Feature distillation weight |
| --- | --- | --- | --- | --- |
| A | Base | Baseline | 0 | 0 |
| B | FC | Forward consistency | 0.15 | 0 |
| O | FD | Feature distillation | 0 | 0.15 |
| P | FC+FD | Combined | 0.15 | 0.15 |

Every row uses material supervision and the four predicted spreads. The baseline in this comparison is distinct from the zero-vector input in the earlier comparison. The FD and FC+FD rows use dose-encoder features. The fused-feature variants in Table S12 retain their separate archive codes Q and R. Ranks are local to each search.

## Data groups and units

1. D1_single_line uses case and law as the key. Units are micrometres and mW. The main_figure flag excludes coarse-only conditions. The calibration flag marks the four fine baseline conditions. SEM panels are original annotated images.
2. D2_index records beam_width in nm and laser_power in mW. g is one-based. Contour arrays have a pitch of 2 micrometres. D2_response_bins holds the 72 binned observations. 
3. D3_split_and_pairs is in the same row order as D2_index. companion_index0 is zero-based and -1 marks no eligible partner. Approximate pairs are directed. Match D3_paired_spreads to the initial experiments by pair_id and to the matched predictions by target_row. Group indices in D3_group_errors and D3_paired_spreads start at zero. The four material regressors in Table S7 were evaluated on exact pairs.
4. D4_key translates column prefixes. D4_matched_predictions columns have the form method_seed_coordinate. source denotes one of 512 held-out material sources. Each has four targets. The true group is included solely for retrospective evaluation. D4_objectives contains paired bootstrap intervals. The field and spread tables use 9,961 approximately matched test pairs.

## Data 5. Response libraries and layer design

* D5_catalogue.csv contains the 1,729 valid libraries ranked by the sum of the group-1 kernel beyond 50 micrometres. The id is a zero-based row in D5_bank.npz. The region is a zero-based cell of the four-by-four stratification. D5_pool.csv contains the 57 retained entries. The two decimal labels identify bins of nearby simulations. They are not inferred compositions.
* D5_bank.npz contains bins, ids (four zero-based source rows in D2_index.csv), surf (16 by 150 per bin), masks (unpack bits on the last axis and reshape to 200 by 300 per response) and fitted-domain extrema lo and hi. The four beam settings are 17.5, 20, 25 and 30 micrometres in increasing order. Groups 1–4 use 60 mW, 5–8 use 80 mW, 9–12 use 100 mW and 13–16 use 120 mW.
* D5_screen.csv covers 57 libraries × 9 layers × 3 geometries. The initial screen used fixed-group boundary deletion. Its kept column is an unused placeholder. D5_shortlist.csv gives the 108 layer comparisons after optimizing with all sixteen groups. D5_selection.csv ranks the four libraries per part by summed counts. The arm name both denotes the 57-library, nine-layer protocol. D5_response_sources.csv identifies the four source simulations for each selected library. beam_width is in nm.
* gyroid, diamond and channel2 correspond to the gyroid, Diamond lattice and non-periodic channel. D5_<geometry>_radial.npz contains the four source fields, original powers and row indices, and sixteen scaled fields. Index scaled_radial[:, :, lateral_map] for centred dose sections. D5_<geometry>_kernels.npz stores design kernels, selected-material replay kernels and a one-based group in anonymous contour order for retrospective matching.
* D5_<geometry>_sites.npz stores yx for all eligible sites in (row, column) order. For one-based layer L take the slice offsets[L-1]:offsets[L]. Multiply pixel coordinates plus 0.5 by 10 micrometres. S01, pair and full index the group at each eligible site from zero, with -1 for unused sites. Uniform exposure uses one-based group 5 everywhere. full refers to all sixteen groups being available. Twelve were used in each geometry.
* D5_single_screen and D5_single_screen_layers compare the sixteen individual groups for the gyroid. D5_layers.csv gives the layer area, site counts, design errors and verified voxel errors for all four layouts per part. D5_responses.csv joins one-based anonymous contour numbers to design groups only after the search. D5_site_counts.csv has one row per layer per part. D5_decomposition.npz gives each contribution, contour number and total dose on the layer 59 cut.

## Data 6. Inversion and verification

* D6_target_masks.npz includes the three sets of twelve masks and the eight separate benchmark tasks. D6_raw/grid/targets.npy is the original anonymous gyroid input. D6_raw/grid/grid_101.npz and grid_201.npz store the material points m, predicted errors e and IoUs i in point, group, contour order. The denominator for a subset is the complete grid size. Fig5c_maps.csv gives the two individual scores and the corresponding minima.
* D6_raw/grid/subsets.csv contains the 4,095 nonempty subsets. Bit j-1 denotes contour j. The index is the zero-based material grid row selected by mean SDF error. heldout.csv records all 24,564 omitted-contour comparisons, with one-based group numbers. curve.csv averages within subset first. The complete set has no omitted target. The four forward files contain the raw Monte Carlo tallies and masks. diagnostic_only.csv gives the separate comparison across all groups. For selection using C7 alone use subset code 64 and grid row 9801. These diagnostic maxima do not enter the held-out scores.
* D6_grid_paired_* and D6_task_generation.csv contain the eight-task comparison. D6_raw/benchmark includes its frozen predictions, evaluation history and sixteen verification files. Generation parameters were withheld. Each method used 1,024 evaluations per task within the training bounds. D6_sdf.json contains group-specific test-set summaries.
* D6_raw/<geometry>/search.json retains the anonymous input digest, original proposals and joint history from the numerical run. The input file next to it is the original mask array. peer and groups use zero-based indices in these JSON records. The CSV tables use one-based ranks, contours and groups. The q array contains estimated dose spreads. The low and high inside joint bound the guided region. The full search bounds are the lo and hi arrays in D5_bank.npz. D6_budget.csv summarizes the searches.
* rank1.npz through rank4.npz preserve raw radial fields, normalization and seed_start. masks1.npz through masks4.npz contain the corresponding sixteen binary masks per material. D6_candidates.csv identifies the frozen ranks, field keys, eligibility and decisions. D6_contours.csv contains the scores at the assigned groups and original_g_posthoc gives the withheld design group. D6_selected_contours.csv extracts the selected rows. D6_all_groups.csv contains the 2,304 local comparisons.
* D6_candidate_layers.csv stores all 1,440 candidate–layer records. D6_raw/<geometry>_volumes.npz contains target, uniform, S01, pair, full and the three unselected ranks. full is rank 1 for gyroid and Diamond and rank 2 for the channel. Use numpy.unpackbits(array, axis=2) for the (120, 1000, 1000) voxel array in layer, row, column order. D6_cross_summary.csv distinguishes layout optimization and material replay. The D6_channel files give lumen projections, section masks and volume and connectivity measurements. Whole-part percentages use the target solid volume.

## Data 7. Printed gyroids

D7_raw includes both registered CT specimens, their paired probe coordinates and the target. The CT arrays are in z,y,x order. D7_sections.csv gives phase and stored slice index. D7_orthogonal_sections.npz contains the sections through row or column 150. D7_probes.csv joins 13,440 common measurements to their normals. print_left and print_right are the confirmed before and after conditions. uniform and inferred are the new simulated reconstructions at the selected gyroid material. D7_orientation.csv and D7_relative_um.csv report absolute and centred medians in micrometres. The two scans represent one specimen per condition.

## Data 8. Workflow configuration

D8_response files are the four original role outputs used to configure the workflow. Their original model identifiers are retained for provenance. D8_configuration.json extracts the numerical policy common to the three searches. D6_raw contains their measured histories and outcomes. No further language-model calls were made for the three sets of twelve masks. D8_07 files cover the LPBF workflow.

## Data 9. LPBF

D9 files use separate five-state and three-class protocols. Array indices for Fig. S19 are zero-based in LPBF_masks.npz. The class codes in predictions start at zero. The rendered matrix axes start at one. For licence, source and modifications, see D9_LPBF_ATTRIBUTION.md.
