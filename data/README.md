# Data

## Lung organ-on-chip spectra (not redistributed)

> D. Marrero, *EISdata (lung organ-on-chip impedance spectra)*, version v2, Zenodo, 2025. doi:10.5281/zenodo.18019171

Download `EISdata.xlsx` from the record and place it here as `data/EISdata.xlsx`.

```
md5  b14d16a260b871a50c20466aa4cfee7b  EISdata.xlsx
```

## Airway epithelium sweeps (prepared arrays included)

Source: Forest Lab, Georgia Tech, GitHub repository `chien0507/memResolvedEEIS`, commit `8c80de5e20a88f04f47a5612d289698ed96b724e` (MIT licence). The data were recorded on an Autolab M204 at 4 µA, with 29 frequencies from 2 Hz to 50 kHz, in 14 experiments (the Apical, Basal and LPS experiment folders; 67 insert files).

`data/derived/` contains the arrays prepared from these repositories:

- `airway_Z.npy`: complex spectra (7,990 sweeps × 29 frequencies);
- `airway_F.npy`: frequency grid;
- `airway_meta.pkl`: one row per sweep, with experiment, insert file (`unit`), experiment block (`block`: X1–X3), full-grid fit (`Rs`, `Rct`, `log10Q`, `alpha`), quality control (`qc`), `usable` (quality-controlled with quality-controlled neighbours) and neighbour indices (`prev_i`, `next_i`);
- `airway_gid.npy`, `airway_gdur.npy`: acquisition group of each frequency (frequencies that share one Nova time stamp; 9 groups, 0 = measured first) and the median duration of each group in seconds over quality-controlled sweeps (instrument time model).

The original data are under the MIT licence (copyright the Forest Lab authors); that licence notice applies to these derived files.

### Rebuilding the airway arrays

`scripts/airway_prepare.py` rebuilds all five files from the raw Nova exports, and `scripts/airway_verify.py` compares the rebuild with `data/derived/`:

```bash
git clone https://github.com/chien0507/memResolvedEEIS ../memResolvedEEIS
git -C ../memResolvedEEIS checkout 8c80de5e20a88f04f47a5612d289698ed96b724e
MEM_REPO=../memResolvedEEIS AIRWAY_OUT=work/airway_rebuilt python -I scripts/airway_prepare.py   # about 30 s on 2 cores
AIRWAY_OUT=work/airway_rebuilt python -I scripts/airway_verify.py
```

The script (1) keeps every 29-point sweep in the Apical/Basal/LPS folders, one `*_freq` file per insert; (2) fits the full grid with the model, bounds and starts of `src/eis_notebook_src.py`; (3) sets `qc` = finite spectrum, solver status > 0, no parameter at a bound and NRMSE ≤ 0.15; (4) splits the date-sorted experiments 5/5/4 into blocks X1–X3; (5) links each sweep to its neighbours in the same file and sets `usable` when the sweep and both neighbours pass QC; (6) derives the acquisition groups from the Nova time column.

The rebuild reproduces the sweeps, spectra, frequency grid, blocks, neighbour links, acquisition groups and QC flags exactly (7,990 sweeps; 7,893 pass QC; 7,755 usable), and the fitted parameters to machine precision (relative difference ≤ 3×10⁻¹⁶). The duration of the last acquisition group differs by 0.16 ms (relative 2×10⁻⁵) from the stored value; the other eight durations are identical.

## Epithelial barriers on chip (prepared arrays included; can be rebuilt)

> J. Fernandes et al., *Real-time monitoring of epithelial barrier function by impedance spectroscopy in a microfluidic platform*, University of Southampton, 2022. doi:10.5258/SOTON/D2138 (CC BY)

The record holds 16 chips (eight 16HBE, eight Caco-2), with 49 frequencies from 1 to 100 kHz. `data/derived/soton_Z.npy`, `soton_F.npy` and `soton_meta.pkl` were produced by `scripts/soton_prepare.py`. To rebuild them, unpack `16HBE_Data.zip` into `data/soton/hbe/` and `Caco_2_Data.zip` into `data/soton/caco/`, then run `python scripts/soton_prepare.py`.

Distributed under CC BY 4.0 with attribution to the record above; please cite it when you use these files.

## Reference designs

- `designs_and_folds.csv`: lung reference designs (Log-K, D-opt16, BDopt16, GA16) and folds, from the authors' earlier analysis.
- `d2_designs.json`: airway reference designs (D-optimal and GA).
- `lung_SA_B2_reps.csv`: refitted representative front members of the earlier NSGA-II configuration (lung, fold B2).

## Checksums (MD5) of `data/derived/`

```
49df4bd21c788642bd6346c43c31f147  airway_F.npy
39612678f5552a8e28d2bda0b846789a  airway_Z.npy
3971a39a11bf6c53f8d9346be767f09b  airway_gdur.npy
11d284f46f8bf886ca7e975f502aee32  airway_gid.npy
253438d4dce18fc57c6b83243240df18  airway_meta.pkl
9b3976d39f00f62e7b134bab443a9bdf  d2_designs.json
a5b097aa142cbb764a070412138c9771  designs_and_folds.csv
c2507a1ff1beadd2fed258b671f36202  lung_SA_B2_reps.csv
62e80dd8bf3ede2d934cb6066ce42611  soton_F.npy
1057d8c00dcc26fc409970359425eb70  soton_Z.npy
c619053af42449ae05b663905f9950cc  soton_meta.pkl
```
