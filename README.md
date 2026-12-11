# Multi-objective frequency selection for impedance monitoring of barrier tissue models

Analysis code for the manuscript:

> S. Anam, A. Zarkasi and A. H. Jamaluddin, "Multi-Objective Frequency Selection for Impedance Monitoring of Barrier Tissue Models," submitted to *IEEE Access*.

The code chooses reduced sets of measurement frequencies, with optional frequency weights, from measured full impedance sweeps. Each design is scored on three objectives:

- **Sweep time.** Cycle-limited, overhead-dominated, or by instrument acquisition group.
- **Precision.** Sandwich covariance of four circuit quantities, without refitting.
- **Model-error bias.** First-order shift from the full-grid estimate of an Rs + (Rct ‖ CPE) fit, without refitting. It can be aggregated as the worst case over training preparations, or bounded over leave-one-preparation-out residual shifts (transfer-aware objective).

The fronts are approximated with SMS-EMOA, seeded with structured designs and backed by an external archive. NSGA-II, NSGA-III, MOPSO and MOGWO are included for comparison. Designs are validated on held-out spectra and on real repeated sweeps from three public data sets.

## Repository layout

| Folder | Contents |
|---|---|
| `src/` | Libraries: `moo_lib.py` (objectives, fitting, problem definition, archive), `moo_ext.py` (transfer-aware objective, group-structured encoding), `algo_cmp_lib.py` (the five optimizers, including the MOPSO and MOGWO implementations), `summary_lib.py` and `algo_cmp_tests.py` (matched comparisons, Hodges–Lehmann, bootstrap, sign-flip tests, Holm), `eis_notebook_src.py` (estimator, perturbations and folds of the lung analysis) |
| `scripts/` | Jobs that produce the fronts, validations and comparisons (see `docs/WORKFLOW.md`) |
| `data/` | Input data (see `data/README.md`); `data/derived/` holds the prepared airway and chip arrays and the reference designs |
| `results/` | The CSV files behind every table and figure of the manuscript (see `results/README.md`) |
| `work/` | Created on first run: intermediate fronts and refits (override with `MOO_WORK`) |

## Installation

```bash
git clone https://github.com/syaifulub/moo-eis-frequency-selection.git
cd moo-eis-frequency-selection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The code was run with Python 3.13 and the package versions pinned in `requirements.txt`.

## Data

- **Lung organ-on-chip spectra** (Marrero 2025, Zenodo, doi:10.5281/zenodo.18019171). This file is not redistributed. Download `EISdata.xlsx` and place it in `data/`.
- **Airway epithelium sweeps** (Forest Lab, Georgia Tech, `chien0507/memResolvedEEIS`; MIT licence). The prepared arrays are in `data/derived/`; `scripts/airway_prepare.py` rebuilds them from the raw exports (see `data/README.md`).
- **Epithelial barriers on chip** (Fernandes et al., University of Southampton, doi:10.5258/SOTON/D2138, CC BY). The prepared arrays are in `data/derived/`, and `scripts/soton_prepare.py` rebuilds them from the raw record.

Details, checksums and licences are in `data/README.md`.

## Running

Every script is run from the repository root, for example:

```bash
PICKS_DS=airway python scripts/pickS_job.py
```

`docs/WORKFLOW.md` lists the order of the jobs and which table or figure each one feeds. The full analysis takes several hours on two cores. The result files in `results/` let you check every number in the manuscript without rerunning anything.

## Citation

If you use this code, please cite the article (see `CITATION.cff`) and the three data records.

## Licence

The code is released under the MIT licence (`LICENSE`). The data keep their own licences (`data/README.md`).
