# Data for geometry-guided inverse design in ceramic stereolithography

Use the archives with the accompanying GitHub source. Keep the large NPZ shards and CT archives intact. The command in README.md reads the compressed files directly. The outer inventory contains byte sizes and SHA-256 digests. The code repository includes a separate member index and figure map.

| Archive | Contents |
|---|---|
| D1_calibration.zip | Formulations, single-line dimensions, measured sections, dose calibration and the independent Fig. 1 example |
| D2_simulation.zip | Sample index, partition, repeated seeds, optical coefficients and binned responses |
| D3_pairs.zip | Target and companion comparisons, group errors and the retained material architecture screen |
| D4_material.zip | Training tables, paired predictions, objective controls and field recovery comparisons |
| D5_design.zip | Design library, independently simulated verification reference, response maps and the 1,080 optimized layouts |
| D6_inference.zip | Anonymous masks, grid responses, held-out results, equal-budget tasks, blind searches, forward responses and part volumes |
| D6_responses.zip | Indexed SDF outputs for 19,456 queries and group-specific material proposals for the aggregate control |
| D7_tomography.zip | CT registrations, paired coordinates, CT sections, wall measurements and the specimen photograph |
| D8_agents.zip | Reviewed role exchanges, state transitions and three frozen execution plans |
| D9_LPBF.zip | LPBF five-state and three-class records, cross-validation outputs, labels, frame IDs and attribution |
| SLA_*.npz | 50 losslessly encoded shards of 2,000 simulations each |
| CT_*.zip | 12 volumes, 512 cubed, unsigned 16-bit voxels with 20 micrometre pitch |
| Training_features.zip | Mask bits, example indices and teacher activations |
| LPBF_masks.npz | Binary masks for 54,595 front-view frames |

The independent design material is stored in D5_design_radial.npz. Its role is to define available local responses. The inferred n and r for each geometry are recorded separately in D6_candidates.csv. Design labels enter the spatial replay after ranking. The suffix channel2 denotes the final non-periodic microchannel.

The design arrays use zero-based group IDs with -1 for an omitted site. Uniform exposure uses group index 4. Each S05 layout is optimized with group index 4 alone, each pair layout with indices 0 and 4, and each all layout with all sixteen settings available. The optimization and verification banks have separate random realizations. The SDF input normalization is inherited from training. Material selection uses the empirical coordinate bounds of the training partition with inward rounding at floating-point boundaries.

The original agent exchanges and plan metadata retain their recorded strings, including references to controls. Only the three in-domain part searches are executed. The additional eight benchmark tasks compare independent aggregation with direct search. Their generation labels are held out during inversion.

The Grid 201 C2/C8 comparison and the C1/C5 frequency analysis use different pairs. The two most frequent contours are used only for the frequency analysis. In the held-out experiment, each material is selected once per subset and may be reused across subsets. The 495 comparisons for pairs share eleven underlying targets.

The LPBF source and modifications are in LPBF_ATTRIBUTION.md. For this release the training array paths are under LPBF/. Supplementary Figs. S18 and S19 use the dataset revision specified there.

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
5. D5_design_radial.npz contains the full-precision design material (material), radial coordinates in micrometres (r_um) and four normalized radial fields (normalized_radial_u, shape 4 by 200 by 150). The beam settings in order are 17.5, 20, 25 and 30 micrometres. For each power P in 60, 80, 100 and 120 mW, multiply the four fields by 2.948 times P/60 to obtain the sixteen local responses. Group numbers increase first by beam setting and then by power. D5_site_counts uses one-based layer and zero-based group0. D5_masks stores eleven masks in contour order. D5_optimization contains design-stage pixel counts. D5_layer_evaluation contains independent replay counts. D5_design_radial and D5_decomposition support Fig. S10.
6. D6_candidates, D6_contours and D6_layers join on geometry and rank. The contour and all-group CSV records use one-based group numbers. The search JSON group arrays use zero-based indices. D6_all_groups includes retrospective tests of the 16 possible settings. Use the assigned setting for the reported candidate overlap.
7. D7_sections lists both the periodic phase and actual zero-based array index. The conventional section is phase 13 / index 42. D7_section_left and D7_section_right are the unmodified 16-bit images of the two registered sections. print_left and print_right denote the 17:34:02 and 17:57:02 scans. Thickness units are micrometres. D7_specimens is the original second photograph. In top-left pixel coordinates the 300 by 300 windows start at (396,166), (463,696) and (468,1339). No association between a photographic position and a scan identifier is assumed.
8. D8_request and D8_response record the four original role exchanges. D8_execution contains the checked gyroid settings. The three geometry-specific plans and event logs document execution with the reviewed plan and training bounds. D8_07 files refer to LPBF descriptor review and planning.
9. D9 files use separate five-state and three-class protocols. Array indices for Fig. S19 are zero-based in LPBF_masks.npz. The class codes in predictions start at zero. The rendered matrix axes start at one. For licence, source and modifications, see D9_LPBF_ATTRIBUTION.md.

The training features include derived, per-observation activations. Model weights are excluded.

## Reproducing the main panels

Use figure_map.csv for panel sources. The D-prefixed source files are under source/ in the corresponding archive. channel2 refers to the non-periodic microchannel in Fig. 6. 

### Design and search

* D5_*_sites.npz contains layer (1–120), yx (zero-based row and column on a 10 micrometre grid) and contour (one-based). Pixel centres are at (index + 0.5) times the pitch. The order of the anonymous masks is the response order. D6_target_masks.npz stores the three sets and the eight comparison tasks. The generation parameters in D6_task_generation.csv are metadata for the existing tasks. Only the search coordinates were constrained to the training interval.
* D6_raw/benchmark/protocol.json records the limits of the 80,000 training samples. Grid points are cell centres. D6_grid_gyroid_compatibility.csv gives the best predicted IoU over 16 settings for every contour and grid point. For Fig. 5c select grid_side 201 and take the minimum over the indicated columns. D6_grid_gyroid_frequency.csv compares the most frequent pair C1 and C5 with all eleven responses.
* Fig. 5d uses D6_grid_subsets.csv (101 by 101 grid). Each nonempty subset has one row. The complete set has no held-out score. The mc column of D6_grid_gyroid_mc_all_heldout.csv gives the Monte Carlo overlap for each withheld contour at its assigned setting. Average within subset before aggregating by k. D6_grid_curve.csv reports the summaries. D6_grid_paired_MC.csv supplies the first-ranked assignments for Fig. 5e. Each arm used 1,024 evaluations per task. The benchmark folder includes the SDF inputs and forward fields.
* D6_raw/stage2 contains the three part searches, one directory for each geometry, including the search inputs, proposals, rankings, radial fields, replay records and final decisions. D6_selected_contours.csv contains the selected assignments. In D6_cross_summary.csv, S05, pair and all are fixed-material design controls. The selected flag identifies the final inverse solution.
* D6_raw/*_volumes.npz contains target, uniform and r1 through r4. Decode each array with numpy.unpackbits(array, axis=2) to recover a stack in layer, row and column order. The archive retains the original binary masks losslessly. For the channel, use D6_channel2_connectivity.csv for the lumen and section measurements.

### Measurements and provenance

D7_raw contains the two registered CT volumes, common coordinates and target reference used for the measurements. In D7_relative_um.csv, inferred refers to the selected gyroid assignment (rank 3). The full original scanner archives remain separate. D7_raw/reference.npz contains the target and sampling geometry. The simulated surfaces are in D6_raw/gyroid_volumes.npz.
