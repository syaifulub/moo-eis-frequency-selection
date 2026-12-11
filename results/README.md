# Supplementary tables

Main configuration of the manuscript: SMS-EMOA with structured seeds and an external archive, worst-case bias over training preparations (median for the single lung series), bias-priority selection. Files ending in `_sms` or starting with `abl_` belong to this configuration and its ablations (Tables 3-5, Figs. 1-5); `optimizer_comparison_allfolds_*` to Table 6. Files without these markers come from the earlier NSGA-II configuration, which appears in the manuscript as an ablation.

| File | Content |
|---|---|
| `lung_matched_comparisons_SA.csv`, `lung_design_summary_SA.csv`, `lung_dominance_SA.csv` | Lung, seeded + archived fronts (Table 3, Fig. 2) |
| `lung_SA_B2_reps.csv` | Refitted representative front members, fold B2 (grey points in Fig. 2) |
| `lung_hypervolume_SA_vs_orig.csv`, `lung_front_dominance_SA_vs_orig.csv` | Ablation: hypervolume, cross-dominance and Log-Kw reach, seeded + archived vs unseeded fronts |
| `lung_matched_comparisons.csv`, `lung_design_summary.csv`, `lung_dominance.csv` | Ablation: unseeded lung fronts (earlier version) |
| `lung_predictor_transfer.csv`, `airway_predictor_transfer.csv` | Predicted vs refitted objectives (Fig. 1) |
| `airway_matched_comparisons_robust.csv`, `..._robust_X2X3.csv`, `airway_design_summary_robust.csv` | Airway, robust objective, cycle-limited time (Table 4, Figs. 3–4) |
| `airway_matched_comparisons.csv`, `..._X2X3.csv`, `airway_design_summary.csv`, `airway_dominance.csv` | Ablation: airway, median objective, unseeded |
| `airway_matched_comparisons_instrument.csv`, `airway_design_summary_instrument.csv` | Instrument group time model (Fig. 5) |
| `airway_matched_comparisons_overhead.csv`, `..._overhead_X2X3.csv`, `airway_design_summary_overhead.csv` | Overhead-dominated time model |
| `airway_instrument_groups.csv` | Acquisition group and median recorded duration of each airway frequency (Table 2) |

Columns: `HL` Hodges–Lehmann difference (front member − reference), `lo`/`hi` 95% bootstrap interval, `p_holm` Holm-adjusted p-value; `dev_phys` deviation, `rep_phys` repeatability, `bias_phys`/`prec_phys` lung bias and precision error, all in L_phys.
| `soton_matched_comparisons_within.csv`, `soton_design_summary_within.csv` | Chip data, within cell line (four chips train, four test), robust objective (Table 5, Fig. 6a) |
| `soton_matched_comparisons_robust.csv`, `soton_design_summary_robust.csv` | Chip data, across cell lines (Caco-2 ↔ 16HBE), robust objective (Table 5, Fig. 6b) |
| `soton_matched_comparisons_median.csv` | Chip data, across cell lines, median objective (ablation) |
| `*_matched_comparisons_biasrule*.csv`, `*_design_summary_biasrule.csv` | Bias-priority selection rule (sensitivity), for lung, airway (all blocks and X2+X3), chip within and across cell lines |
| `selection_rule_summary.csv` | Counts of significant wins and losses under both selection rules (Table 5) |
| `airway_instrument_enumeration.csv` | Exhaustive enumeration of group-level designs under the instrument time model vs the NSGA-II front |
| `lung_matched_comparisons_SA.csv` | Also serves as Supplementary Table S1 (lung matched comparisons, moved from the main text) |
| `ext_GRP_airway_*` | Instrument-aware group-structured encoding (airway, instrument time): matched comparisons, precision- and bias-priority rules |
| `ext_DR_*` , `transfer_aware_summary.csv` | Transfer-aware (distributionally robust) bias objective with bias-priority selection: airway, chip within and across cell lines |

- hv_trace_B2.csv: hypervolume per 10 generations, lung fold B2, both grids, three configurations (main = seeded + archive; seed_noarch; orig = random start, no archive), three seeds each (Fig. 2d, e).
- optimizer_comparison_runs.csv: per run (problem, optimizer, seed) hypervolume and IGD+ against the union front of the problem, front size, evaluations, run time.
- optimizer_comparison_picks.csv: for each optimizer's pooled front, the bias-priority selection for each reference design, its predicted objectives on the training data and its held-out deviation (median over units of per-unit median L_phys from the full-grid estimate); rows with algorithm "reference" are the reference designs themselves.
- optimizer_comparison_summary.csv: the summary behind Table 6.
- optimizer_comparison_allfolds_fronts_by_problem.csv / _fronts.csv: hypervolume, IGD+, front share and run time per problem and optimizer, and their summary by data family (Table 6, first block).
- optimizer_comparison_allfolds_unit_differences.csv: per held-out unit, the mean over reference designs of (deviation of the alternative's selection - deviation of NSGA-II's selection).
- optimizer_comparison_allfolds_tests.csv: Hodges-Lehmann estimates, bootstrap intervals, sign-flip p values and Holm-adjusted p values (Table 6, second block).
- optimizer_comparison_allfolds_median_deviation.csv: median held-out deviation of each optimizer's selections and of the references by family (Table 6, third block; "_other" rows: lung folds F and P, not tested).
- optimizer_comparison_chip_directions.csv: the chip transfer split by direction.
- optimizer_comparison_runs/picks/summary.csv: the earlier single-split comparison, superseded by the all-fold files.
- *_sms.csv: results of the main configuration (SMS-EMOA). lung_matched_sms.csv, airway_matched_sms(_X2X3).csv, chip_within/across(_transfer_aware)_matched_sms.csv: matched comparisons behind Tables 3-5; *_design_summary_sms.csv: every validated design with predicted and refitted metrics (Figs. 1, 3-5); airway_group_matched_SMS.csv: group-structured design (Section IV-F); airway_transfer_sms.csv: refit-free prediction against refitting (Fig. 1b, c). Files without the suffix belong to the earlier NSGA-II configuration, now an ablation.
- transfer_aware_{airway,within,across}_matched_sms.csv: transfer-aware objective with SMS-EMOA (Table 5, Table 4 last column).
- abl_*_matched.csv: matched comparisons for the SMS-EMOA ablations of Table 5 (PREC precision-priority rule, MED median aggregation, NOSA no seeding or archive, OVH overhead-dominated time).
- chip_cell_line_contrast.csv: full-grid fit parameters of quality-controlled chip sweeps by cell line (R_ct, alpha, characteristic frequency, per-chip ranges), median relative residual by band, and the ratio of test- to training-predicted bias of the selections; source of the cell-line paragraph in the Discussion.
