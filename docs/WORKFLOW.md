# Workflow

Run every script from the repository root. Intermediate results go to `work/` (or `$MOO_WORK`). Later steps reuse the refits of earlier ones, so run the steps in this order.

## 1. Inputs

| Step | Script | Output in `work/` |
|---|---|---|
| Lung spectra | place `EISdata.xlsx` in `data/` | read by `src/moo_lib.py` |
| Chip data (optional rebuild) | `python scripts/soton_prepare.py` (raw record unpacked into `data/soton/`) | `soton_meta.pkl`, `soton_Z.npy`, `soton_F.npy` |
| Airway data | copied from `data/derived/` on first run; optional rebuild: `MEM_REPO=... python -I scripts/airway_prepare.py`, then `scripts/airway_verify.py` (see `data/README.md`) | `airway_meta.pkl`, `airway_Z.npy`, `airway_F.npy`, `airway_gid.npy`, `airway_gdur.npy` |

## 2. NSGA-II fronts and reference-design refits (earlier configuration, reused as an ablation)

| Script | Environment | Output |
|---|---|---|
| `lung_nsga_job.py` | – | `fronts_lung/` (random start, no archive) |
| `lung_nsga2_job.py` | `MOO_VAR=SA` | `fronts_lung_SA/` (structured seeds, archive) |
| `lung_val_job.py`, `lung_val2_job.py` | `MOO_VAR=SA` | `val_lung/`, `val_lung_SA/` (held-out refits) |
| `airway_job2.py` | `MOO_VARS=S,SR,SRovh,SRinst` | `airway_S/`, `airway_SR/`, `airway_SRovh/`, `airway_SRinst/` |
| `soton_job.py`, `soton_job_within.py` | `MOO_VARS=SR,S` / `SRw` | `soton_SR/`, `soton_SRw/` |
| `pickB_job.py` | `PICKB_DS=lung,airway,chip_cross,chip_within` | `val_lung_SAb/`, `airway_SRb/`, `soton_SRb/`, `soton_SRwb/` (bias-priority selections; NSGA-II row of Table 5) |
| `ext_job.py` | `EXT_MODE=...` | NSGA-II transfer-aware and group-structured runs (earlier version) |

## 3. Optimizer comparison (Table 6)

| Script | Output |
|---|---|
| `algo_cmp_job.py`, `algo_cmp_job_all.py` | `algo_cmp/` (five optimizers × 27 problems × three seeds) |
| `algo_cmp_eval_all.py` | `algo_cmp_front_quality.csv`, `algo_cmp_heldout_units.csv` |
| `src/algo_cmp_tests.py` (exec in Python after loading `moo_lib.py`) | Hodges–Lehmann and sign-flip tests with Holm adjustment |
| `algo_cmp_job.py` + `algo_cmp_analysis.py` | earlier single-split comparison |

## 4. Main configuration: SMS-EMOA (Tables 3–5, Figs. 1–5)

| Script | Environment | Output |
|---|---|---|
| `pickS_job.py` | `PICKS_DS=lung,airway,chip_cross,chip_within` | `val_lung_SMS/`, `airway_SMS/`, `soton_SMS/`, `soton_SMSw/` |
| `ext_job_sms.py` | `EXT_MODE=GRP_airway EXT_GEN=250`; `EXT_MODE=DR_chip_cross`, `DR_airway`, `DR_chip_within` with `EXT_GEN=300` | `ext_*_SMS/` (Sec. IV-F, last column of Table 4, transfer-aware row of Table 5) |
| `sms_ablation_job.py` | `ABL_MODE=PREC` (all `PICKS_DS`), `MED` (airway, chip_cross), `NOSA` (lung, airway), `OVH` (airway) | `*_SMS_PREC/`, `*_SMS_MED/`, `*_SMS_NOSA/`, `*_SMS_OVH/` (Table 5) |
| `hv_trace_job.py` | – | hypervolume traces (Fig. 2d, e) |

## 5. Summaries

`src/summary_lib.py` provides `lung_design_summary`, `lung_matched`, `airway_summary`, `airway_matched`, `transfer` and `dominance`. These functions turn the folders above into the tables in `results/`. Every CSV in `results/` names the folder and the comparison it summarizes (see `results/README.md`).

## Seeds and determinism

Optimizer seeds are 1, 2 and 3. Noise perturbations use fixed streams (`perturb(..., stream=11)`). With the pinned package versions the runs are reproducible on one machine. Floating-point differences between machines can change individual front members but not the reported conclusions.
