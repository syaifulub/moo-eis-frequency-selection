# %% [markdown]
# # Reduced-frequency EIS for lung organ-on-chip: complete experiment notebook
#
# This notebook reproduces **every experiment and statistic** used in the Methods, Results and Discussion of
# *Uniform Grid Thinning Versus Optimized Frequency Selection for Reduced-Frequency Impedance Spectroscopy of Barrier Tissue Models*.
#
# **What it does**
# 1. Audits the raw workbook `EISdata.xlsx` (97 spectra, 28 frequencies).
# 2. Fits the full-grid pseudo-references and builds the misspecified (two-dispersion) spectra.
# 3. Estimates the empirical measurement-noise level (basis for the 3 % / 10 % scenarios).
# 4. Builds the frequency designs: Full28, Log16, local D-optimal (D-opt16), pseudo-Bayesian D-optimal (BDopt16) and GA16, in 9 folds with 3-label buffers,
#    and estimates the analyzer-agnostic acquisition time of every design.
# 5. Main experiment: paired perturbations N1, N2, N3, R3, M3 (R replicates per spectrum) + sensitivity runs (global weighting, alpha <= 1.1).
# 6. K-curve experiment: Log-K and BDopt-K for K = 8, 12, 16, 20, 24 (N1, N2).
# 7. Statistics: Hodges–Lehmann shifts, block sign-flip permutation tests, moving-block bootstrap CIs, Holm, non-inferiority across margins, Wald coverage, boundary rates.
# 8. Figures and LaTeX tables for the paper, and `key_numbers.json` for writing Results/Discussion.
#
# **How to run**
# * **Google Colab**: upload this notebook, run the first cell; when asked, upload `EISdata.xlsx` (or set `DATA_PATH` to a Drive path).
# * **Local**: put `EISdata.xlsx` next to the notebook; Python ≥ 3.10 with numpy, scipy, pandas, openpyxl, matplotlib, joblib.
# * Set `MODE = "quick"` for a ~5-minute smoke test, `MODE = "full"` for the paper results (~45 min on 2 cores; faster with more cores).
#
# All randomness derives from one master seed, so a full run reproduces the paper numbers exactly.

# %%
# ============================== CONFIGURATION ==============================
MODE = "full"                 # "full" (paper results) or "quick" (smoke test)
DATA_PATH = "EISdata.xlsx"    # path to the workbook
OUT_DIR = "eis_results"       # all tables, figures and CSVs are written here
N_JOBS = -1                   # parallel workers (-1 = all cores)
REUSE = True                  # reuse saved designs/experiments in OUT_DIR when the configuration is unchanged

import os, sys, json, time, re, platform, warnings
from pathlib import Path
import numpy as np, pandas as pd, scipy
from scipy.optimize import least_squares
from scipy.stats import wilcoxon
import matplotlib
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
warnings.filterwarnings("ignore", category=RuntimeWarning)

FULL = MODE == "full"
CFG = dict(
    MASTER_SEED=20261105,
    R=50 if FULL else 8,                  # paired replicates per spectrum and scenario
    K=16, K_LIST=(8, 12, 16, 20, 24),     # main reduced size and K-curve sizes
    BUFFER=3,                             # labels removed on each side of a test block
    GA=dict(pop=24, gen=30 if FULL else 6, tour=3, elite=2, pmut=0.30, inner_sheets=8, inner_reps=4, inner_scen="N2"),
    DOPT=dict(n_random=20 if FULL else 4, eps_rel=1e-9, bayes_max_refs=40),
    MISSPEC=dict(R2_frac=0.20, tau_ratio=10.0, alpha2=0.70),
    UB_ALPHA_SENS=1.1,
    BLOCK=5, BLOCK_SENS=(3, 10), NBOOT=5000 if FULL else 500, NPERM=5000 if FULL else 500,
    MARGIN=0.02, MARGINS=(0.01, 0.015, 0.02, 0.03, 0.05), MIN_INTERIOR=10 if FULL else 3,
)
OUT = Path(OUT_DIR); (OUT / "figures").mkdir(parents=True, exist_ok=True); (OUT / "tables").mkdir(exist_ok=True)
T0 = time.time()
CFG_KEY = json.dumps(CFG, sort_keys=True, default=str)
def cached(name):
    """True if OUT/name exists and was produced with the current configuration."""
    f, k = OUT / name, OUT / (name + ".cfg")
    return REUSE and f.exists() and k.exists() and k.read_text() == CFG_KEY
def mark(name): (OUT / (name + ".cfg")).write_text(CFG_KEY)
print(f"MODE={MODE}  R={CFG['R']}  cores={os.cpu_count()}  python={platform.python_version()}  numpy={np.__version__}  "
      f"scipy={scipy.__version__}  pandas={pd.__version__}  matplotlib={matplotlib.__version__}")
TW = 372 / 72.27   # journal text width (inches): figures are made at print size and included without scaling
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "figure.titlesize": 8, "lines.markersize": 4, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
                     "pdf.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
                     "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold",
                     "mathtext.sf": "Liberation Sans", "mathtext.cal": "Liberation Sans"})   # journal requirement: Arial/Helvetica lettering, embedded TrueType fonts

# %%
# Locate the data (uploads it on Colab if it is not found)
if not Path(DATA_PATH).exists():
    try:
        from google.colab import files  # type: ignore
        print("EISdata.xlsx not found - please upload it.")
        up = files.upload(); DATA_PATH = next(iter(up))
    except ImportError:
        raise FileNotFoundError(f"{DATA_PATH} not found; place EISdata.xlsx next to the notebook or set DATA_PATH.")
print("Data:", Path(DATA_PATH).resolve())

# %% [markdown]
# ## 1. Data audit
# Sheets are read by **label** (S1–S97), not by workbook position (the workbook stores them in reverse order).
# Frequency, Re Z and Im Z are taken from columns E–G; columns A–C duplicate them with the sign of Im reversed.

# %%
def load_workbook(path):
    xls = pd.ExcelFile(path); spectra, audit = {}, []
    for pos, s in enumerate(xls.sheet_names):
        lab = int(re.search(r"S(\d+)$", s).group(1))
        a = pd.read_excel(path, sheet_name=s, header=None)
        v = a.iloc[:, [4, 5, 6]].apply(pd.to_numeric, errors="coerce")
        n_raw = len(v); v = v.dropna(); v = v[v.iloc[:, 0] > 0]
        v = v.drop_duplicates(subset=v.columns[0]).sort_values(v.columns[0])
        mirror = bool(np.allclose(a.iloc[:, 0], a.iloc[:, 4]) and np.allclose(a.iloc[:, 1], a.iloc[:, 5]) and np.allclose(a.iloc[:, 2], -a.iloc[:, 6]))
        spectra[lab] = (v.iloc[:, 0].to_numpy(float), v.iloc[:, 1].to_numpy(float) + 1j * v.iloc[:, 2].to_numpy(float))
        audit.append(dict(label=lab, sheet=s, position=pos, n_raw=n_raw, n_valid=len(v), cols_AC_mirror_EG=mirror))
    labels = np.array(sorted(spectra)); f = spectra[labels[0]][0]
    assert all(np.allclose(spectra[l][0], f) for l in labels), "frequency grids differ"
    return labels, f, np.vstack([spectra[l][1] for l in labels]), pd.DataFrame(audit).sort_values("label")

LABELS, F, ZOBS, AUDIT = load_workbook(DATA_PATH)
NF = len(F)
ratio = F[1:] / F[:-1]
adj_re = [np.corrcoef(ZOBS[i].real, ZOBS[i + 1].real)[0, 1] for i in range(len(LABELS) - 1)]
adj_im = [np.corrcoef(ZOBS[i].imag, ZOBS[i + 1].imag)[0, 1] for i in range(len(LABELS) - 1)]
data_audit = dict(n_spectra=len(LABELS), labels_complete=bool(list(LABELS) == list(range(1, 98))),
                  first_sheet_in_workbook=AUDIT.sort_values("position").sheet.iloc[0], n_freq=NF,
                  f_min=float(F.min()), f_max=float(F.max()), points_per_decade=float(np.log(10) / np.log(ratio.mean())),
                  all_sheets_28_valid=bool((AUDIT.n_valid == NF).all()), cols_AC_mirror_EG=bool(AUDIT.cols_AC_mirror_EG.all()),
                  adj_corr_median_Re=float(np.median(adj_re)), adj_corr_median_Im=float(np.median(adj_im)),
                  adj_corr_min_Re=float(np.min(adj_re)), adj_corr_min_Im=float(np.min(adj_im)))
json.dump(data_audit, open(OUT / "data_audit.json", "w"), indent=1)
print(json.dumps(data_audit, indent=1))

# %% [markdown]
# ## 2. Model, estimator and pseudo-references
# $Z(\omega)=R_s+R_{ct}/(1+R_{ct}Q(j\omega)^\alpha)$, fitted in $x=(R_s,R_{ct},\log_{10}Q,\alpha)$ with modulus-weighted residuals,
# bounded TRF, analytic Jacobian, tolerances $10^{-10}$, three starts (data-driven + two CPE variants).

# %%
LB = np.array([1.0, 1.0, -10.0, 0.5]); UB = np.array([1e4, 1e5, -3.0, 1.0])
UB_A11 = np.array([1e4, 1e5, -3.0, CFG["UB_ALPHA_SENS"]])
TOL = dict(xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=500)
PNAMES = ["Rs", "Rct", "log10Q", "alpha"]
STARTS = [None, (-5.0, 0.80), (-7.0, 0.97)]

def model(f, x):
    Rs, Rct, lq, a = x; w = 2 * np.pi * np.asarray(f)
    return Rs + Rct / (1 + Rct * 10.0 ** lq * (1j * w) ** a)

def model2(f, x, x2):
    R2, lq2, a2 = x2; w = 2 * np.pi * np.asarray(f)
    return model(f, x) + R2 / (1 + R2 * 10.0 ** lq2 * (1j * w) ** a2)

def jac_model(f, x):
    Rs, Rct, lq, a = x; w = 2 * np.pi * np.asarray(f); Q = 10.0 ** lq
    jwa = (1j * w) ** a; D = 1 + Rct * Q * jwa
    return np.column_stack([np.ones_like(w, dtype=complex), 1 / D ** 2, -Rct ** 2 * jwa / D ** 2 * Q * np.log(10),
                            -Rct ** 2 * Q * jwa * np.log(1j * w) / D ** 2])

def init_point(z, ub=UB):
    x0 = np.array([max(1.0, z.real.min()), max(10.0, z.real.max() - z.real.min()), -6.3, 0.9])
    return np.clip(x0, LB + 1e-6, ub - 1e-6)

def fit(f, z, weighting="modulus", starts=STARTS, ub=UB):
    wgt = 1.0 / np.abs(z) if weighting == "modulus" else np.full(len(z), 1.0 / np.sqrt(np.mean(np.abs(z) ** 2)))
    fun = lambda x: (lambda r: np.r_[r.real, r.imag])((model(f, x) - z) * wgt)
    jac = lambda x: (lambda J: np.vstack([J.real, J.imag]))(jac_model(f, x) * wgt[:, None])
    best, base = None, init_point(z, ub)
    for s in starts:
        x0 = base.copy()
        if s is not None: x0[2], x0[3] = s
        r = least_squares(fun, np.clip(x0, LB + 1e-6, ub - 1e-6), jac=jac, bounds=(LB, ub), method="trf", **TOL)
        if best is None or r.cost < best.cost: best = r
    return best

def at_bound(x, ub=UB, rel=1e-6):
    return bool(np.any(np.abs(x - LB) <= rel * (1 + np.abs(LB))) or np.any(np.abs(x - ub) <= rel * (1 + np.abs(ub))))

def ceff(x):  # Hsu-Mansfeld effective capacitance of the Rct || CPE branch
    return (10.0 ** x[2]) ** (1 / x[3]) * x[1] ** ((1 - x[3]) / x[3])

def phys(x): return np.array([x[0], x[1], 10.0 ** x[2], x[3]])

# Pseudo-references for three estimator variants: modulus (main), global (sensitivity), modulus with alpha<=1.1 (sensitivity)
VARIANTS = {"modulus": ("modulus", UB), "global": ("global", UB), "modulus_a11": ("modulus", UB_A11)}
XSTAR, ZSTAR, ref_rows = {}, {}, []
for v, (w, ub) in VARIANTS.items():
    X = []
    for i, l in enumerate(LABELS):
        r = fit(F, ZOBS[i], weighting=w, ub=ub); X.append(r.x); zh = model(F, r.x)
        ref_rows.append(dict(variant=v, label=l, Rs=r.x[0], Rct=r.x[1], log10Q=r.x[2], Q=10 ** r.x[2], alpha=r.x[3], Ceff=ceff(r.x),
                             status=r.status, at_bound=at_bound(r.x, ub), cond_J=np.linalg.cond(r.jac),
                             nrmse=np.sqrt(np.mean(np.abs(zh - ZOBS[i]) ** 2) / np.mean(np.abs(ZOBS[i]) ** 2)),
                             max_rel_resid=np.max(np.abs(zh - ZOBS[i]) / np.abs(ZOBS[i]))))
    XSTAR[v] = np.array(X); ZSTAR[v] = np.array([model(F, x) for x in X])
REFS = pd.DataFrame(ref_rows); REFS.to_csv(OUT / "pseudo_reference_fits.csv", index=False)

# Misspecified (two-dispersion) spectra and their full-grid single-dispersion projections (targets for M3)
M = CFG["MISSPEC"]; ZMIS, XMIS, mis_rows = {}, {}, []
for v, (w, ub) in VARIANTS.items():
    Zm, Xm = [], []
    for i, l in enumerate(LABELS):
        x = XSTAR[v][i]; tau1 = (x[1] * 10.0 ** x[2]) ** (1 / x[3]); R2 = M["R2_frac"] * x[1]
        q2 = np.log10((M["tau_ratio"] * tau1) ** M["alpha2"] / R2)
        zm = model2(F, x, (R2, q2, M["alpha2"])); r = fit(F, zm, weighting=w, ub=ub); Zm.append(zm); Xm.append(r.x)
        if v == "modulus":
            mis_rows.append(dict(label=l, R2=R2, log10Q2=q2, f_peak2_Hz=1 / (2 * np.pi * M["tau_ratio"] * tau1),
                                 misfit_nrmse=np.sqrt(np.mean(np.abs(model(F, r.x) - zm) ** 2) / np.mean(np.abs(zm) ** 2))))
    ZMIS[v], XMIS[v] = np.array(Zm), np.array(Xm)
MIS = pd.DataFrame(mis_rows); MIS.to_csv(OUT / "misspecification_projection.csv", index=False)

m = REFS[REFS.variant == "modulus"]
print(m[["Rs", "Rct", "log10Q", "alpha", "Ceff", "nrmse", "max_rel_resid", "cond_J"]].describe().round(5).to_string())
print("converged:", m.status.gt(0).all(), " at bound:", int(m.at_bound.sum()),
      f" | M3 projection misfit {MIS.misfit_nrmse.min():.4f}-{MIS.misfit_nrmse.max():.4f} (median {MIS.misfit_nrmse.median():.4f})")

# %%
# Figure R1: data overview
fig = plt.figure(figsize=(TW, 3.9)); gs = fig.add_gridspec(2, 2, width_ratios=(1.05, 1)); cm = plt.cm.viridis
ax = [fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])]
for l in (1, 20, 39, 58, 78, 97):
    z = ZOBS[l - 1]; ax[0].plot(z.real, -z.imag, "o-", ms=2.5, lw=0.8, color=cm((l - 1) / 96), label=f"S{l}")
ax[0].set_xlabel(r"Re $Z$ ($\Omega$)"); ax[0].set_ylabel(r"$-$Im $Z$ ($\Omega$)"); ax[0].legend(frameon=False, handlelength=1.2); ax[0].set_title("(a) Measured spectra", loc="left")
for a, c, lab, t in ((ax[1], "Rct", r"$R_{ct}$ ($\Omega$)", "(b)"), (ax[2], "alpha", r"$\alpha$", "(c)")):
    a.plot(m.label, m[c], ".", color="#1f4e79")
    for lo, hi in [(1, 20), (39, 58), (78, 97)]: a.axvspan(lo, hi, color="0.92", zorder=0)
    for xv in (50.5, 68.5): a.axvline(xv, color="0.5", ls="--", lw=0.8)
    a.set_xlabel("Spectrum label" if c == "alpha" else ""); a.set_ylabel(lab); a.set_title(f"{t} Full-grid {lab.split(' (')[0]}", loc="left")
ax[1].tick_params(labelbottom=False)
plt.tight_layout(); plt.savefig(OUT / "figures/figR1_data_overview.pdf"); plt.savefig(OUT / "figures/figR1_data_overview.png"); plt.show()

# %% [markdown]
# ## 3. Empirical measurement-noise level
# Two independent estimates justify the perturbation levels:
# * **Fit residual**: relative residual $|Z_{obs}-Z^\star|/|Z^\star|$ of the full-grid fits (upper bound on noise + model error).
# * **Sweep second difference**: for consecutive sweeps in the stable segment S69–S97, $\delta_i=(Z_{i+1}-2Z_i+Z_{i-1})/|Z_i|$ removes a locally linear drift;
#   for independent proportional noise $E|\delta|^2=6\sigma^2$, so $\hat\sigma=\sqrt{\overline{|\delta|^2}/6}$ (an upper bound if the drift is curved).

# %%
rel_res = np.abs(ZOBS - ZSTAR["modulus"]) / np.abs(ZSTAR["modulus"])
noise = dict(fit_residual_rms=float(np.sqrt(np.mean(rel_res ** 2))), fit_residual_median=float(np.median(rel_res)),
             fit_residual_p95=float(np.percentile(rel_res, 95)))
seg_est = {}
for name, (lo, hi) in {"S69-97": (69, 97), "S51-68": (51, 68), "S21-50": (21, 50), "S1-20": (1, 20)}.items():
    idx = np.arange(lo, hi + 1) - 1
    d = np.array([(ZOBS[i + 1] - 2 * ZOBS[i] + ZOBS[i - 1]) / np.abs(ZOBS[i]) for i in idx[1:-1]])
    seg_est[name] = dict(sigma_hat=float(np.sqrt(np.mean(np.abs(d) ** 2) / 6)),
                         sigma_hat_robust=float(np.median(np.abs(d)) / np.sqrt(6 * np.log(2))),   # Rayleigh median -> sigma
                         per_freq=np.sqrt(np.mean(np.abs(d) ** 2, axis=0) / 6).tolist())
noise["second_difference"] = {k: {kk: vv for kk, vv in v.items() if kk != "per_freq"} for k, v in seg_est.items()}
json.dump(dict(noise, per_freq_S69_97=seg_est["S69-97"]["per_freq"], freq_Hz=F.tolist()), open(OUT / "noise_estimate.json", "w"), indent=1)
print(json.dumps(noise, indent=1))

fig, ax = plt.subplots(figsize=(TW, 2.7))
ax.semilogx(F, 100 * np.sqrt(np.mean(rel_res ** 2, axis=0)), "o-", ms=3, label="Full-grid fit residual (RMS)")
ax.semilogx(F, 100 * np.array(seg_est["S69-97"]["per_freq"]), "s-", ms=3, label=r"Sweep 2nd difference, S69–S97 ($\hat\sigma$)")
for lv, ls in ((3, "--"), (10, ":")): ax.axhline(lv, color="0.4", ls=ls, lw=0.8)
ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Relative level (%)"); ax.legend(frameon=False)
plt.tight_layout(); plt.savefig(OUT / "figures/figR2_noise_levels.pdf"); plt.savefig(OUT / "figures/figR2_noise_levels.png"); plt.show()

# %% [markdown]
# ### 3b. Agreement with the data provider's published fits (optional)
# The Zenodo deposit (Marrero 2025, doi:10.5281/zenodo.18019171) includes the provider's own full-grid fits of the same circuit
# (`EISdata_fitting_results.zip` -> `comprehensive_fitting_results_EISdata.xlsx`). If that file is placed next to the notebook,
# this cell compares it with our pseudo-references under both residual weightings. The cell is skipped if the file is absent.

# %%
PROVIDER_FILE = Path("comprehensive_fitting_results_EISdata.xlsx")
PROVIDER = None
if PROVIDER_FILE.exists():
    pr = pd.read_excel(PROVIDER_FILE); pr["label"] = pr.Sheet.str.extract(r"S(\d+)$").astype(int)
    area = float(np.median(pr.TEER_ohm_cm2 / pr.Rct))
    rows_ = []
    for v in ("global", "modulus"):
        m_ = pr.merge(REFS[REFS.variant == v], on="label", suffixes=("_p", ""))
        for name, a, b in (("Rs", "Rs_p", "Rs"), ("Rct", "Rct_p", "Rct"), ("Q", "Kcpe", "Q"), ("alpha", "alpha_p", "alpha")):
            lr = np.abs(np.log(m_[a] / m_[b])); rows_.append(dict(our_variant=v, parameter=name, median_abs_log_ratio=lr.median(), max_abs_log_ratio=lr.max()))
        lr = np.abs(np.log(m_.C_eff_uF_cm2 / (m_.Ceff / area * 1e6)))
        rows_.append(dict(our_variant=v, parameter="Ceff", median_abs_log_ratio=lr.median(), max_abs_log_ratio=lr.max()))
    PROVIDER = pd.DataFrame(rows_); PROVIDER.to_csv(OUT / "provider_agreement.csv", index=False)
    mo, gl = REFS[REFS.variant == "modulus"].set_index("label"), REFS[REFS.variant == "global"].set_index("label")
    WEIGHTING_EFFECT = pd.DataFrame([dict(parameter=k, median_abs_log_ratio=float(np.median(np.abs(np.log(mo[k] / gl[k])))),
                                          max_abs_log_ratio=float(np.max(np.abs(np.log(mo[k] / gl[k]))))) for k in ("Rs", "Rct", "Q", "alpha", "Ceff")])
    WEIGHTING_EFFECT.to_csv(OUT / "weighting_effect.csv", index=False)
    json.dump(dict(area_cm2=area, label_equals_timeline_plus_1=bool((pr.Timeline == pr.label - 1).all()),
                   largest_TEER_steps_at=pr.sort_values("label").set_index("label").TEER_ohm_cm2.diff().abs().nlargest(2).index.tolist()),
              open(OUT / "provider_meta.json", "w"), indent=1)
    print(f"membrane area implied by provider TEER: {area:.3f} cm2"); display(PROVIDER.round(6)); display(WEIGHTING_EFFECT.round(4))
    fig, ax = plt.subplots(1, 2, figsize=(TW, 2.4))
    for a_, k, lab_ in ((ax[0], "Q", r"$Q$"), (ax[1], "Ceff", r"$C_{\rm eff}$")):
        a_.plot(mo.index, 100 * (mo[k] / gl[k] - 1), ".", color="#1f4e79")
        a_.axhline(0, color="0.4", lw=0.8); a_.set_xlabel("Spectrum label"); a_.set_ylabel(f"Change in {lab_} (%)")
    plt.tight_layout(); plt.savefig(OUT / "figures/figS4_weighting_effect.pdf"); plt.savefig(OUT / "figures/figS4_weighting_effect.png"); plt.show()
else:
    print("Provider fitting results not found - section skipped.")

# %% [markdown]
# ## 4. Folds and frequency designs
# Folds: blocked (B1–B3), forward (F1–F3) and data-driven session folds (P1–P3), each with a 3-label buffer.
# Designs: **Log-K** (no data), **D-opt16** (local, at the training median), **BDopt** (pseudo-Bayesian: mean log-det over training
# pseudo-references), **GA16** (recovery-driven genetic algorithm).

# %%
B = CFG["BUFFER"]
def blocked(lo, hi): return [l for l in range(1, 98) if l < lo - B or l > hi + B], list(range(lo, hi + 1))
def forward(tr_end, lo, hi): return list(range(1, tr_end - B + 1)), list(range(lo, hi + 1))
FOLDS = {"B1": blocked(1, 20), "B2": blocked(39, 58), "B3": blocked(78, 97),
         "F1": forward(49, 50, 65), "F2": forward(65, 66, 81), "F3": forward(81, 82, 97),
         "P1": blocked(1, 50), "P2": blocked(51, 68), "P3": blocked(69, 97)}
FAMILY = {k: {"B": "blocked", "F": "forward", "P": "session"}[k[0]] for k in FOLDS}

def log_indices(k):
    t = np.geomspace(F.min(), F.max(), k); idx = []
    for v in t:
        for j in np.argsort(np.abs(np.log(F) - np.log(v))):
            if int(j) not in idx: idx.append(int(j)); break
    return tuple(sorted(idx))

def info_mats(x0):
    J = jac_model(F, x0) / np.abs(model(F, x0))[:, None]
    return np.einsum("qi,qj->qij", J.real, J.real) + np.einsum("qi,qj->qij", J.imag, J.imag)   # [NF,4,4]

def dopt(Xnom, k, seed):
    """Maximise mean_t log det(sum_{q in S} M_t[q] + eps_t I) over |S|=k (single x0 -> local design)."""
    Ms = np.array([info_mats(x) for x in Xnom])                       # [T,NF,4,4]
    eps = CFG["DOPT"]["eps_rel"] * np.trace(Ms.sum(1), axis1=1, axis2=2) / 4
    def crit(S): return float(np.mean(np.linalg.slogdet(Ms[:, list(S)].sum(1) + eps[:, None, None] * np.eye(4))[1]))
    def exchange(S):
        S = list(S); best = crit(S); improved = True
        while improved:
            improved = False
            for a in list(S):
                for b in range(NF):
                    if b in S: continue
                    T = [b if q == a else q for q in S]; c = crit(T)
                    if c > best + 1e-12: S, best, improved = T, c, True; break
                if improved: break
        return tuple(sorted(S)), best
    S = []
    while len(S) < k: S.append(max((q for q in range(NF) if q not in S), key=lambda q: crit(S + [q])))
    cands = [exchange(S)]; rng = np.random.default_rng(seed)
    for _ in range(CFG["DOPT"]["n_random"]): cands.append(exchange(rng.choice(NF, k, replace=False)))
    return max(cands, key=lambda t: t[1])

def bayes_refs(train):
    tr = np.array(sorted(train)); nmax = CFG["DOPT"]["bayes_max_refs"]
    sel = tr[np.unique(np.round(np.linspace(0, len(tr) - 1, min(nmax, len(tr)))).astype(int))]
    return XSTAR["modulus"][sel - 1]

# ---- noise generator shared by GA and evaluation
SCEN = {"N1": (0.03, False), "N2": (0.10, False), "N3": (0.10, True), "R3": (0.03, False), "M3": (0.03, False)}
SCEN_ORDER = list(SCEN)
def perturb(label, scen, rep, zbase, stream=0):
    level, spikes = SCEN[scen]
    rng = np.random.default_rng(np.random.SeedSequence([CFG["MASTER_SEED"], stream, int(label), SCEN_ORDER.index(scen), int(rep)]))
    n = len(zbase); z = zbase + level * np.abs(zbase) * (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    if spikes:
        pos = rng.choice(n, 3, replace=False); z[pos] += 0.5 * np.abs(zbase[pos]) * np.exp(1j * rng.uniform(0, 2 * np.pi, 3))
    return z

def ga_run(fold_name, train, Zs, Xs, seed):
    g = CFG["GA"]; K = CFG["K"]; tr = np.array(sorted(train))
    inner = tr[np.unique(np.round(np.linspace(0, len(tr) - 1, g["inner_sheets"])).astype(int))]
    noisy = {(l, q): perturb(l, g["inner_scen"], q, Zs[l - 1], stream=1) for l in inner for q in range(g["inner_reps"])}
    cache = {}
    def obj(S):
        if S not in cache:
            sub = np.array(S); L = []
            for (l, q), z in noisy.items():
                r = fit(F[sub], z[sub], starts=[None]); L.append(np.mean(np.abs(np.log(phys(r.x) / phys(Xs[l - 1])))))
            cache[S] = float(np.mean(L))
        return cache[S]
    rng = np.random.default_rng(np.random.SeedSequence([CFG["MASTER_SEED"], 2, seed]))
    pop = [tuple(sorted(rng.choice(NF, K, replace=False).tolist())) for _ in range(g["pop"])]; pop[0] = log_indices(K)
    hist = []
    for gen in range(g["gen"] + 1):
        fv = [obj(S) for S in pop]; order = np.argsort(fv)
        hist.append(dict(fold=fold_name, gen=gen, best=fv[order[0]], median=float(np.median(fv)), n_eval=len(cache)))
        if gen == g["gen"]: break
        new = [pop[j] for j in order[:g["elite"]]]
        def tour():
            c = rng.choice(g["pop"], g["tour"], replace=False); return pop[min(c, key=lambda j: fv[j])]
        while len(new) < g["pop"]:
            a, b = set(tour()), set(tour()); child = set(a & b); pool = list((a | b) - child); rng.shuffle(pool)
            child |= set(pool[:K - len(child)])
            if rng.random() < g["pmut"]:
                o = rng.choice(sorted(child)); i_ = rng.choice([q for q in range(NF) if q not in child]); child.remove(o); child.add(int(i_))
            new.append(tuple(sorted(int(c) for c in child)))
        pop = new
    return fold_name, min(pop, key=obj), hist, len(cache)

K = CFG["K"]
if cached("designs_and_folds.csv") and cached("ga_convergence.csv"):
    _d = pd.read_csv(OUT / "designs_and_folds.csv")
    DES = {(r.design, r.fold, int(r.K)): tuple(int(q) for q in str(r.idx).split(",")) for r in _d.itertuples()}
    GA_HIST = pd.read_csv(OUT / "ga_convergence.csv"); print("designs reloaded from", OUT)
else:
    DES = None
t = time.time()
if DES is None:
    DES = {}            # DES[(design, fold, K)] = tuple of indices
    for fo, (tr, te) in FOLDS.items():
        DES[("Log16", fo, K)] = log_indices(K); DES[("Full28", fo, NF)] = tuple(range(NF))
        xmed = np.median(XSTAR["modulus"][np.array(tr) - 1], axis=0)
        DES[("Dopt16", fo, K)] = dopt([xmed], K, seed=list(FOLDS).index(fo))[0]
        DES[("BDopt16", fo, K)] = dopt(bayes_refs(tr), K, seed=100 + list(FOLDS).index(fo))[0]
    for k in CFG["K_LIST"]:                                       # K-curve designs (session folds -> every spectrum tested once)
        for fo in ("P1", "P2", "P3"):
            DES[("LogK", fo, k)] = log_indices(k)
            DES[("BDoptK", fo, k)] = DES[("BDopt16", fo, K)] if k == K else dopt(bayes_refs(FOLDS[fo][0]), k, seed=200 + 10 * k + int(fo[1]))[0]
    print(f"D-optimal designs done in {time.time() - t:.0f}s")

    t = time.time()
    ga_out = Parallel(n_jobs=N_JOBS)(delayed(ga_run)(fo, FOLDS[fo][0], ZSTAR["modulus"], XSTAR["modulus"], list(FOLDS).index(fo)) for fo in FOLDS)
    GA_HIST = pd.DataFrame([h for o in ga_out for h in o[2]]); GA_HIST.to_csv(OUT / "ga_convergence.csv", index=False); mark("ga_convergence.csv")
    for fo, S, hist, ne in ga_out: DES[("GA16", fo, K)] = tuple(S)
    print(f"GA done in {time.time() - t:.0f}s; unique evaluations per fold:", {o[0]: o[3] for o in ga_out})

DESIGNS = pd.DataFrame([dict(design=d, fold=fo, K=k, family=FAMILY[fo], idx=",".join(map(str, S)), freqs_Hz=";".join(f"{F[q]:.6g}" for q in S),
                             train=",".join(map(str, FOLDS[fo][0])), test=",".join(map(str, FOLDS[fo][1]))) for (d, fo, k), S in DES.items()])
DESIGNS.to_csv(OUT / "designs_and_folds.csv", index=False); mark("designs_and_folds.csv")

# Figure R3: selected frequencies of every design
rows_ = [(d, fo) for (d, fo, k) in DES if d in ("Dopt16", "BDopt16", "GA16")]
fig, ax = plt.subplots(figsize=(TW, 4.6))
ylabels = ["Log16"] + [f"{d} {fo}" for d, fo in rows_]
mat = [np.isin(range(NF), DES[("Log16", "B1", K)])] + [np.isin(range(NF), DES[(d, fo, K)]) for d, fo in rows_]
ax.imshow(np.array(mat), aspect="auto", cmap="Greys", interpolation="nearest")
ax.set_yticks(range(len(ylabels)), ylabels)
ax.set_xticks(range(0, NF, 3), [f"{F[q]:.0f}" for q in range(0, NF, 3)], rotation=45); ax.set_xlabel("Frequency (Hz)")
plt.tight_layout(); plt.savefig(OUT / "figures/figR3_design_frequencies.pdf"); plt.savefig(OUT / "figures/figR3_design_frequencies.png"); plt.show()

# %% [markdown]
# ### 4b. Analyzer-agnostic acquisition-time estimate
# A frequency-domain analyzer spends at least $N_c$ excitation cycles plus a fixed overhead $t_0$ (settling, switching, transfer) at each frequency:
# $T(\mathcal S)=\sum_{f\in\mathcal S}(N_c/f+t_0)$. The relative time $\rho=T(\mathcal S)/T(\mathcal S_{28})$ lies between the
# **cycle-limited** value $\rho_c=\sum_{\mathcal S}f^{-1}/\sum_{\mathcal S_{28}}f^{-1}$ ($t_0=0$) and the **overhead-limited** value $K/28$ ($t_0\to\infty$).

# %%
def rel_time(idx, Nc=1.0, t0=0.0):
    f_ = F[list(idx)]; return float((np.sum(Nc / f_) + len(f_) * t0) / (np.sum(Nc / F) + NF * t0))
TIME = pd.DataFrame([dict(design=d, fold=fo, K=k, n=len(S), rho_cycle=rel_time(S), rho_overhead=len(S) / NF,
                          rho_Nc10_t0_50ms=rel_time(S, 10, 0.05), f_min=float(F[min(S)]), n_below_1kHz=int(np.sum(F[list(S)] < 1000)))
                     for (d, fo, k), S in DES.items()])
TIME.to_csv(OUT / "acquisition_time.csv", index=False)
TIME_SUM = TIME.groupby(["design", "K"]).agg(rho_cycle_median=("rho_cycle", "median"), rho_cycle_min=("rho_cycle", "min"),
                                             rho_cycle_max=("rho_cycle", "max"), rho_overhead=("rho_overhead", "first"),
                                             n_below_1kHz_median=("n_below_1kHz", "median")).reset_index()
TIME_SUM.to_csv(OUT / "acquisition_time_summary.csv", index=False)
print(f"Full28 cycle-time sum: {np.sum(1 / F) * 1e3:.1f} ms per excitation cycle; {int(np.sum(F < 1000))} of {NF} frequencies below 1 kHz")
display(TIME_SUM.round(3))

# %% [markdown]
# ## 5. Main experiment and K-curve
# Each task refits R paired replicates of one spectrum with one design. R3 perturbs the measured spectrum (keeps the real residual);
# M3 perturbs the two-dispersion spectrum and targets its full-grid projection.

# %%
def eval_task(idx, label, variant, scen_list, wald, f, zbase_by_scen, target_by_scen, zref_by_scen, R):
    w, ub = VARIANTS[variant]; sub = np.array(idx); out = []
    for sc in scen_list:
        zb, xs, zr = zbase_by_scen[sc], target_by_scen[sc], zref_by_scen[sc]
        for rep in range(R):
            z = perturb(label, sc, rep, zb); r = fit(f[sub], z[sub], weighting=w, ub=ub)
            parts = np.abs(np.log(phys(r.x) / phys(xs))); zh = model(f, r.x)
            row = dict(idx=",".join(map(str, idx)), label=label, variant=variant, scen=sc, rep=rep, L_log=parts.mean(),
                       e_Rs=parts[0], e_Rct=parts[1], e_Q=parts[2], e_alpha=parts[3], e_Ceff=abs(np.log(ceff(r.x) / ceff(xs))),
                       nrmse_ref=np.sqrt(np.mean(np.abs(zh - zr) ** 2) / np.mean(np.abs(zr) ** 2)),
                       fail=r.status <= 0, boundary=at_bound(r.x, ub), nfev=r.nfev,
                       xh_Rs=r.x[0], xh_Rct=r.x[1], xh_q=r.x[2], xh_alpha=r.x[3])
            if wald and sc in ("N1", "N2"):
                Jp = np.linalg.pinv(r.jac.T @ r.jac); s2 = {"oracle": (SCEN[sc][0] / np.sqrt(2)) ** 2, "est": 2 * r.cost / max(2 * len(sub) - 4, 1)}
                for tag, v in s2.items():
                    se = np.sqrt(np.maximum(np.diag(Jp) * v, 0))
                    for nm, c in zip(PNAMES, np.abs(r.x - xs) <= 1.959964 * se): row[f"cov_{tag}_{nm}"] = float(c)
            out.append(row)
    return out

def scen_inputs(label, variant):
    i = label - 1
    zb = {"N1": ZSTAR[variant][i], "N2": ZSTAR[variant][i], "N3": ZSTAR[variant][i], "R3": ZOBS[i], "M3": ZMIS[variant][i]}
    tg = {"N1": XSTAR[variant][i], "N2": XSTAR[variant][i], "N3": XSTAR[variant][i], "R3": XSTAR[variant][i], "M3": XMIS[variant][i]}
    zr = {s: (ZSTAR[variant][i] if s != "M3" else model(F, XMIS[variant][i])) for s in SCEN}
    return zb, tg, zr

TASKS = {}   # (idx, label, variant) -> (scen_list, wald)
def add_task(idx, label, variant, scens, wald=False):
    key = (tuple(idx), int(label), variant); old = TASKS.get(key, ((), False))
    TASKS[key] = (tuple(dict.fromkeys(old[0] + tuple(scens))), old[1] or wald)
ALL5 = list(SCEN)
for l in LABELS:
    add_task(DES[("Log16", "B1", K)], l, "modulus", ALL5, True); add_task(DES[("Full28", "B1", NF)], l, "modulus", ALL5, True)
    add_task(DES[("Log16", "B1", K)], l, "global", ["N1", "N3"]); add_task(DES[("Full28", "B1", NF)], l, "global", ["N1", "N3"])
    add_task(DES[("Log16", "B1", K)], l, "modulus_a11", ["N1", "N2", "N3"]); add_task(DES[("Full28", "B1", NF)], l, "modulus_a11", ["N1", "N2", "N3"])
for (d, fo, k), S in DES.items():
    te = FOLDS[fo][1]
    if d in ("Dopt16", "BDopt16", "GA16"):
        for l in te: add_task(S, l, "modulus", ALL5)
    if d in ("LogK", "BDoptK"):
        for l in te: add_task(S, l, "modulus", ["N1", "N2"])
print(f"{len(TASKS)} tasks, {sum(len(v[0]) for v in TASKS.values()) * CFG['R']:,} refits")

t = time.time()
if cached("replicates.csv.gz"):
    REP = pd.read_csv(OUT / "replicates.csv.gz", low_memory=False); print(f"replicates reloaded ({len(REP):,} refits)")
else:
    results = Parallel(n_jobs=N_JOBS, batch_size=4, verbose=0)(
        delayed(eval_task)(idx, l, v, sc, wd, F, *scen_inputs(l, v), CFG["R"]) for (idx, l, v), (sc, wd) in TASKS.items())
    REP = pd.DataFrame([r for res in results for r in res]); del results
    REP.to_csv(OUT / "replicates.csv.gz", index=False); mark("replicates.csv.gz")
    print(f"main + K-curve experiment: {len(REP):,} refits in {(time.time() - t) / 60:.1f} min")
for c in ("fail", "boundary"): REP[c] = REP[c].astype(bool)

# %% [markdown]
# ## 6. Statistics
# Unit of analysis = spectrum (median over replicates). Primary: Log16 vs Full28, median $L_{\log}$, N1–N3, all 97 spectra.
# Inference: Hodges–Lehmann shift, block sign-flip permutation test (block 5), moving-block bootstrap CI (block 5), Holm within families.
# Wilcoxon p-values (assume independence) are reported for comparison only.

# %%
REP["L_noQ"] = REP[["e_Rs", "e_Rct", "e_alpha"]].mean(axis=1)
REP["L_phys"] = REP[["e_Rs", "e_Rct", "e_Ceff", "e_alpha"]].mean(axis=1)
def cvar(x):
    v = np.sort(np.asarray(x)); k = int(np.ceil(0.1 * len(v))); return v[-k:].mean()
g = REP.groupby(["idx", "label", "variant", "scen"])
SHEET = g.agg(med_L=("L_log", "median"), med_LnoQ=("L_noQ", "median"), med_Lphys=("L_phys", "median"), fail=("fail", "mean"),
              boundary=("boundary", "mean"), med_nrmse=("nrmse_ref", "median"), e_Rs=("e_Rs", "median"), e_Rct=("e_Rct", "median"),
              e_Q=("e_Q", "median"), e_Ceff=("e_Ceff", "median"), e_alpha=("e_alpha", "median")).reset_index()
SHEET["cvar90"] = g["L_log"].apply(cvar).values
SHEET.to_csv(OUT / "per_sheet_summary.csv", index=False)

RNG = np.random.default_rng(CFG["MASTER_SEED"])
def hl(d):
    i, j = np.triu_indices(len(d)); return np.median((d[i] + d[j]) / 2)
def boot_ci(d, block):
    n = len(d); nb = int(np.ceil(n / block)); est = np.empty(CFG["NBOOT"])
    for b in range(CFG["NBOOT"]):
        st = RNG.integers(0, n - block + 1, nb); est[b] = hl(d[np.concatenate([np.arange(s, s + block) for s in st])[:n]])
    return np.percentile(est, [2.5, 97.5])
def perm_p(d, block):
    n = len(d); blk = np.arange(n) // block; nb = blk.max() + 1; i, j = np.triu_indices(n)
    t0 = abs(np.median((d[i] + d[j]) / 2)); cnt = 0; done = 0
    while done < CFG["NPERM"]:
        m_ = min(250, CFG["NPERM"] - done); s = RNG.choice([-1.0, 1.0], size=(m_, nb))[:, blk] * d
        cnt += np.sum(np.abs(np.median((s[:, i] + s[:, j]) / 2, axis=1)) >= t0 - 1e-15); done += m_
    return (1 + cnt) / (1 + CFG["NPERM"])

def sheet_rows(design, fold, k, labels, scen, variant="modulus"):
    idx = ",".join(map(str, DES[(design, fold, k)]))
    return SHEET[(SHEET.idx == idx) & (SHEET.variant == variant) & (SHEET.scen == scen) & SHEET.label.isin(labels)]

def pool(design, k, family, scen, variant="modulus"):
    folds = [fo for fo in FOLDS if FAMILY[fo] == family]
    return pd.concat([sheet_rows(design, fo, k, FOLDS[fo][1], scen, variant) for fo in folds])

CMP = []
def compare(role, family, comp, scen, metric, A, B_, block=None, extra=None):
    block = block or CFG["BLOCK"]
    mm = A.merge(B_, on="label", suffixes=("_a", "_b")).sort_values("label"); d = (mm[f"{metric}_a"] - mm[f"{metric}_b"]).to_numpy()
    if len(d) < 2 * block:
        print(f"skipped {role}/{family}/{comp}/{scen}: only {len(d)} paired spectra"); return
    lo, hi = boot_ci(d, block)
    CMP.append(dict(role=role, family=family, comparison=comp, scen=scen, metric=metric, block=block, n=len(d),
                    med_a=mm[f"{metric}_a"].median(), med_b=mm[f"{metric}_b"].median(), HL=hl(d), ci_lo=lo, ci_hi=hi,
                    p_block=perm_p(d, block), p_wilcoxon=wilcoxon(d).pvalue if np.any(d != 0) else 1.0,
                    frac_a_better=float(np.mean(d < 0)), **(extra or {})))

ALL = list(range(1, 98)); t = time.time()
L16 = lambda sc, v="modulus": sheet_rows("Log16", "B1", K, ALL, sc, v); F28 = lambda sc, v="modulus": sheet_rows("Full28", "B1", NF, ALL, sc, v)
for sc in ("N1", "N2", "N3"): compare("primary", "all", "Log16 - Full28", sc, "med_L", L16(sc), F28(sc))
for met in ("med_LnoQ", "med_Lphys"):
    for sc in ("N1", "N2", "N3"): compare("secondary-endpoint", met, "Log16 - Full28", sc, met, L16(sc), F28(sc))
for sc in ("R3", "M3"):
    for met in ("med_L", "med_Lphys"): compare("robustness", met, "Log16 - Full28", sc, met, L16(sc), F28(sc))
for fam in ("blocked", "forward", "session"):
    for sc in ALL5:
        P = {d: pool(d, K, fam, sc) for d in ("Dopt16", "BDopt16", "GA16")}
        P["Log16"] = pool("Log16", K, fam, sc); P["Full28"] = pool("Full28", NF, fam, sc)
        for a in ("Dopt16", "BDopt16", "GA16"):
            for b in ("Log16", "Full28"): compare("secondary", fam, f"{a} - {b}", sc, "med_L", P[a], P[b])
for sc in ("N1", "N3"): compare("sensitivity", "global-weighting", "Log16 - Full28", sc, "med_L", L16(sc, "global"), F28(sc, "global"))
for sc in ("N1", "N2", "N3"): compare("sensitivity", "alpha<=1.1", "Log16 - Full28", sc, "med_L", L16(sc, "modulus_a11"), F28(sc, "modulus_a11"))
for bl in CFG["BLOCK_SENS"]:
    for sc in ("N1", "N2", "N3"): compare("sensitivity", f"block={bl}", "Log16 - Full28", sc, "med_L", L16(sc), F28(sc), block=bl)
# interior-only
li, fi = ",".join(map(str, DES[("Log16", "B1", K)])), ",".join(map(str, DES[("Full28", "B1", NF)]))
mm = REP[(REP.variant == "modulus") & REP.idx.isin([li, fi]) & REP.scen.isin(["N1", "N2", "N3"])]
wide = mm.pivot_table(index=["label", "scen", "rep"], columns="idx", values=["L_log", "boundary"], aggfunc="first")
inter = wide[(wide[("boundary", li)] == 0) & (wide[("boundary", fi)] == 0)]["L_log"].reset_index()
INTERIOR_N = {}
for sc in ("N1", "N2", "N3"):
    gg = inter[inter.scen == sc].groupby("label"); keep = gg.size()[lambda s: s >= CFG["MIN_INTERIOR"]].index; INTERIOR_N[sc] = int(len(keep))
    compare("sensitivity", "interior-only", "Log16 - Full28", sc, "med_L",
            gg[li].median().loc[keep].rename("med_L").reset_index(), gg[fi].median().loc[keep].rename("med_L").reset_index())
# K-curve (session folds pooled = all 97 spectra)
for k in CFG["K_LIST"]:
    for sc in ("N1", "N2"):
        for met in ("med_L", "med_Lphys"):
            compare("kcurve", f"K={k}", "LogK - Full28", sc, met, pool("LogK", k, "session", sc), F28(sc), extra=dict(K=k))
            compare("kcurve", f"K={k}", "BDoptK - LogK", sc, met, pool("BDoptK", k, "session", sc), pool("LogK", k, "session", sc), extra=dict(K=k))
CMP = pd.DataFrame(CMP); CMP["p_holm"] = np.nan
for _, gr in CMP.groupby(["role", "family"]):
    o = gr.p_block.sort_values().index; run = 0
    for r_, ix in enumerate(o): run = max(run, min(1.0, (len(o) - r_) * CMP.loc[ix, "p_block"])); CMP.loc[ix, "p_holm"] = run
for mg in CFG["MARGINS"]: CMP[f"NI_{mg}"] = CMP.ci_hi < mg
CMP.to_csv(OUT / "comparisons.csv", index=False)
print(f"{len(CMP)} comparisons in {time.time() - t:.0f}s")
pd.set_option("display.width", 220)
show = ["role", "family", "comparison", "scen", "metric", "n", "med_a", "med_b", "HL", "ci_lo", "ci_hi", "p_block", "p_holm", "NI_0.02"]
display(CMP[CMP.role.isin(["primary", "secondary-endpoint", "robustness", "sensitivity"])][show].round(4))

# %%
# Secondary comparisons of trained designs (significant after Holm are flagged)
sec = CMP[CMP.role == "secondary"].copy(); sec["sig"] = sec.p_holm < 0.05
display(sec[["family", "comparison", "scen", "n", "med_a", "med_b", "HL", "ci_lo", "ci_hi", "p_holm", "sig"]].round(4))

# %%
# Descriptive tables: per parameter, per fold, coverage, boundary/failure, neighbour variability
PP = []
for d, idx_ in (("Log16", li), ("Full28", fi)):
    for sc in ALL5:
        s = SHEET[(SHEET.idx == idx_) & (SHEET.variant == "modulus") & (SHEET.scen == sc)]
        PP.append(dict(design=d, scen=sc, **{c: s[c].median() for c in ("med_L", "med_LnoQ", "med_Lphys", "cvar90", "e_Rs", "e_Rct", "e_Q", "e_Ceff", "e_alpha", "med_nrmse")},
                       boundary=s.boundary.mean(), fail=s.fail.mean()))
PP = pd.DataFrame(PP); PP.to_csv(OUT / "per_parameter_summary.csv", index=False); display(PP.round(4))

FOLDTAB = []
for fo in FOLDS:
    for d, k in (("Log16", K), ("Dopt16", K), ("BDopt16", K), ("GA16", K), ("Full28", NF)):
        for sc in ALL5:
            s = sheet_rows(d, fo, k, FOLDS[fo][1], sc)
            FOLDTAB.append(dict(fold=fo, family=FAMILY[fo], design=d, scen=sc, n=len(s), med_L=s.med_L.median(), med_Lphys=s.med_Lphys.median(),
                                cvar90=s.cvar90.median(), boundary=s.boundary.mean(), fail=s.fail.mean()))
FOLDTAB = pd.DataFrame(FOLDTAB); FOLDTAB.to_csv(OUT / "per_fold_summary.csv", index=False)

cov_cols = [c for c in REP.columns if c.startswith("cov_")]
W = REP[(REP.variant == "modulus") & REP.idx.isin([li, fi]) & REP.scen.isin(["N1", "N2"])].copy()
W["design"] = np.where(W.idx == li, "Log16", "Full28"); W["subset"] = np.where(W.label <= 20, "S1-20", "S21-97")
COV = pd.concat([W.groupby(["design", "scen"])[cov_cols].mean().assign(subset="all"),
                 W.groupby(["design", "scen", "subset"])[cov_cols].mean().reset_index(level=2),
                 W[~W.boundary.astype(bool)].groupby(["design", "scen"])[cov_cols].mean().assign(subset="interior")]).reset_index()
COV.to_csv(OUT / "wald_coverage.csv", index=False); display(COV.round(3))

REP["segment"] = pd.cut(REP.label, [0, 20, 50, 68, 97], labels=["S1-20", "S21-50", "S51-68", "S69-97"])
BND = REP.groupby(["variant", "scen", "segment"], observed=True)[["fail", "boundary"]].mean().reset_index(); BND.to_csv(OUT / "boundary_failure_rates.csv", index=False)

mr = REFS[REFS.variant == "modulus"].sort_values("label"); Pm = np.c_[mr.Rs, mr.Rct, mr.Q, mr.alpha]; Pc = np.c_[mr.Rs, mr.Rct, mr.Ceff, mr.alpha]
nbL = np.abs(np.log(Pm[1:] / Pm[:-1])).mean(1); nbP = np.abs(np.log(Pc[1:] / Pc[:-1])).mean(1)
segs = pd.cut(mr.label.values[1:], [0, 20, 50, 68, 97], labels=["S1-20", "S21-50", "S51-68", "S69-97"])
NEIGH = dict(L_log=dict(median=float(np.median(nbL)), q25=float(np.percentile(nbL, 25)), q75=float(np.percentile(nbL, 75)),
                        by_segment={str(s): float(np.median(nbL[segs == s])) for s in segs.categories}),
             L_phys=dict(median=float(np.median(nbP)), by_segment={str(s): float(np.median(nbP[segs == s])) for s in segs.categories}),
             interior_spectra=INTERIOR_N)
json.dump(NEIGH, open(OUT / "neighbour_variability.json", "w"), indent=1); print(json.dumps(NEIGH, indent=1))

# %% [markdown]
# ## 7. Figures for Results and Discussion

# %%
# Figure R4: forest plot, Log16 - Full28 (HL and 95% block-bootstrap CI) across endpoints and scenarios
fp = CMP[(CMP.comparison == "Log16 - Full28") & CMP.role.isin(["primary", "secondary-endpoint", "robustness"])].copy()
name = {"med_L": r"$L_{\log}$", "med_LnoQ": r"$L_{\rm noQ}$", "med_Lphys": r"$L_{\rm phys}$"}
fp["lab"] = [f"{name[m_]}  {s}" for m_, s in zip(fp.metric, fp.scen)]
order = [(m_, s) for m_ in ("med_L", "med_LnoQ", "med_Lphys") for s in ALL5]
fp["o"] = [order.index((m_, s)) for m_, s in zip(fp.metric, fp.scen)]; fp = fp.sort_values("o", ascending=False)
fig, ax = plt.subplots(figsize=(TW, 3.6)); y = np.arange(len(fp))
for yy, (_, r) in zip(y, fp.iterrows()):   # colour-blind safe: filled blue circle = non-inferior, open orange square = crosses margin
    ok = r.ci_hi < CFG["MARGIN"]
    ax.errorbar(r.HL, yy, xerr=[[r.HL - r.ci_lo], [r.ci_hi - r.HL]], fmt="o" if ok else "s", ms=4.5,
                color="#1f5aa6" if ok else "#d55e00", mfc="#1f5aa6" if ok else "white", mew=1.2, elinewidth=1.4, capsize=2)
ax.axvline(0, color="0.3", lw=0.8); ax.axvline(CFG["MARGIN"], color="0.3", lw=0.8, ls="--")
ax.set_yticks(y, fp.lab); ax.set_xlabel("Log16 − Full28: shift in median per-spectrum error (HL, 95% CI)")
ax.text(CFG["MARGIN"], len(fp) - 0.3, " margin 0.02", va="bottom")
ax.errorbar([], [], xerr=[], fmt="o", color="#1f5aa6", label="non-inferior")
ax.errorbar([], [], xerr=[], fmt="s", color="#d55e00", mfc="white", mew=1.2, label="crosses margin")
ax.legend(frameon=False, loc="lower right")
plt.tight_layout(); plt.savefig(OUT / "figures/figR4_forest_log16_vs_full28.pdf"); plt.savefig(OUT / "figures/figR4_forest_log16_vs_full28.png"); plt.show()

# %%
# Figure R5: parameter-specific errors
fig, ax = plt.subplots(1, 3, figsize=(TW, 2.3), sharey=False)
pars = [("e_Rs", r"$R_s$"), ("e_Rct", r"$R_{ct}$"), ("e_Q", r"$Q$"), ("e_Ceff", r"$C_{\rm eff}$"), ("e_alpha", r"$\alpha$")]
for a, sc in zip(ax, ("N1", "N2", "N3")):
    x = np.arange(len(pars)); w = 0.38
    for j, (d, c) in enumerate((("Log16", "#2166ac"), ("Full28", "#bababa"))):
        r = PP[(PP.design == d) & (PP.scen == sc)].iloc[0]; a.bar(x + (j - 0.5) * w, [r[p] for p, _ in pars], w, color=c, label=d)
    a.set_xticks(x, [n for _, n in pars]); a.set_title(sc, loc="left")
ax[0].set_ylabel(r"median $|\ln(\hat\theta/\theta^\star)|$"); ax[0].legend(frameon=False, handlelength=1.0)
plt.tight_layout(); plt.savefig(OUT / "figures/figR5_parameter_errors.pdf"); plt.savefig(OUT / "figures/figR5_parameter_errors.png"); plt.show()

# %%
# Figure R6: K-curve
fig, ax = plt.subplots(1, 2, figsize=(TW, 2.9))
for a, met, ttl in ((ax[0], "med_L", r"median $L_{\log}$"), (ax[1], "med_Lphys", r"median $L_{\rm phys}$")):
    for sc, ls in (("N1", "-"), ("N2", "--")):
        for d, c in (("LogK", "#2166ac"), ("BDoptK", "#d6604d")):
            yv = [pool(d, k, "session", sc)[met].median() for k in CFG["K_LIST"]]
            a.plot(CFG["K_LIST"], yv, ls, marker="o", ms=3, color=c, label=f"{d.replace('K', '-K')} {sc}")
        a.axhline(F28(sc)[met].median(), color="0.4", ls=ls, lw=0.8)
    a.set_xlabel("Number of frequencies K"); a.set_ylabel(ttl); a.set_xticks(CFG["K_LIST"])
h_, l_ = ax[0].get_legend_handles_labels(); fig.legend(h_, l_, loc="lower center", ncol=4, frameon=False, handlelength=1.6, columnspacing=1.0)
ax[1].text(CFG["K_LIST"][0], F28("N1")["med_Lphys"].median(), "Full28", va="top", ha="left", color="0.3")
plt.tight_layout(rect=(0, 0.1, 1, 1)); plt.savefig(OUT / "figures/figR6_k_curve.pdf"); plt.savefig(OUT / "figures/figR6_k_curve.png"); plt.show()
KC = []
for k in CFG["K_LIST"]:
    for sc in ("N1", "N2"):
        for d in ("LogK", "BDoptK"):
            s = pool(d, k, "session", sc); KC.append(dict(K=k, scen=sc, design=d, med_L=s.med_L.median(), med_Lphys=s.med_Lphys.median(), boundary=s.boundary.mean()))
KC = pd.DataFrame(KC); KC.to_csv(OUT / "k_curve_summary.csv", index=False); display(KC.round(4))

# %%
# Figure R7: trained designs relative to Log16 (HL, 95% CI) by fold family
sd = CMP[(CMP.role == "secondary") & CMP.comparison.str.endswith("Log16")].copy()
DSTYLE = (("Dopt16", "#d6604d", "o", "D-opt16"), ("BDopt16", "#762a83", "s", "BDopt16"), ("GA16", "#1b7837", "^", "GA16"))
fig, ax = plt.subplots(1, 3, figsize=(TW, 3.0), sharey=True)
for a, fam in zip(ax, ("blocked", "forward", "session")):
    s = sd[sd.family == fam]
    for i_, sc in enumerate(ALL5):
        if i_ % 2 == 0: a.axhspan(i_ - 0.5, i_ + 0.5, color="0.95", zorder=0)
    for j, (dname, c, mk, lab) in enumerate(DSTYLE):
        q = s[s.comparison.str.startswith(dname + " ")].set_index("scen").loc[ALL5]
        yy = np.arange(len(ALL5)) + (j - 1) * 0.26
        sig = q.p_holm.values < 0.05
        a.errorbar(q.HL, yy, xerr=[q.HL - q.ci_lo, q.ci_hi - q.HL], fmt="none", ecolor=c, elinewidth=1.2, capsize=2)
        a.scatter(q.HL[sig], yy[sig], marker=mk, s=16, color=c, zorder=3, label=lab)
        a.scatter(q.HL[~sig], yy[~sig], marker=mk, s=16, facecolors="white", edgecolors=c, zorder=3)
    a.axvline(0, color="0.3", lw=0.8); a.set_title(fam.capitalize(), loc="left")
    a.set_ylim(-0.6, len(ALL5) - 0.4)
ax[0].set_yticks(range(len(ALL5)), ALL5)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.supxlabel("Design − Log16 (HL, 95% CI)", y=0.02)
plt.tight_layout(rect=(0, 0.03, 1, 0.92))
plt.savefig(OUT / "figures/figR7_trained_vs_log16.pdf"); plt.savefig(OUT / "figures/figR7_trained_vs_log16.png"); plt.show()

# %%
# Figure R8: boundary solutions by segment, and GA convergence (supplementary)
fig, ax = plt.subplots(2, 1, figsize=(TW, 4.6))
b = BND[BND.variant == "modulus"].pivot(index="segment", columns="scen", values="boundary")[ALL5]
b.plot(kind="bar", ax=ax[0], width=0.8, colormap="viridis"); ax[0].set_ylabel("Boundary-solution rate"); ax[0].set_xlabel(""); ax[0].legend(frameon=False, ncol=5)
ax[0].tick_params(axis="x", rotation=0)
for i_, (fo, d) in enumerate(GA_HIST.groupby("fold")): ax[1].plot(d.gen, d.best, color=plt.cm.tab10(i_), label=fo)
ax[1].set_yscale("log"); ax[1].set_xlabel("GA generation"); ax[1].set_ylabel(r"best inner mean $L_{\log}$"); ax[1].legend(frameon=False, ncol=9, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.0, columnspacing=0.7)
plt.tight_layout(); plt.savefig(OUT / "figures/figR8_boundary_and_ga.pdf"); plt.savefig(OUT / "figures/figR8_boundary_and_ga.png"); plt.show()

# %% [markdown]
# ## 7b. Pre-specified confirmatory test of the grid-density mechanism
# Predictions and design are fixed in `PREREGISTRATION_density_mechanism.md` (written and hashed before this cell was first run; not lodged in a public registry,
# although the file's heading says "pre-registered").
# A non-uniform reference grid G (21 points, density profile of the airway grid mapped onto 100 Hz–100 kHz) is thinned to 12 points by
# logarithmic spacing (Log12), uniform index (Idx12) and Log12 with quadrature weights (Log12w). Outcome: deviation from the full-G estimate of the same spectrum.

# %%
import hashlib
PREREG = Path("PREREGISTRATION_density_mechanism.md"); PREREG_SHA = "fe8864d6a3090f479484b99d056ae839aff71b7e712d106b04027599a82e0c31"
MECH = None
if PREREG.exists():
    assert hashlib.sha256(PREREG.read_bytes()).hexdigest() == PREREG_SHA, "protocol file has changed"
    G_IDX = np.array([0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 24, 27]); FGr = F[G_IDX]; KG = 12
    def m_log_idx(Fs, k):
        t = np.geomspace(Fs.min(), Fs.max(), k); idx = []
        for v in t:
            for j in np.argsort(np.abs(np.log(Fs) - np.log(v))):
                if int(j) not in idx: idx.append(int(j)); break
        return np.array(sorted(idx))
    MD = {"Full-G": np.arange(len(G_IDX)), "Log12": m_log_idx(FGr, KG), "Idx12": np.unique(np.round(np.linspace(0, len(G_IDX) - 1, KG)).astype(int))}
    MD["Log12w"] = MD["Log12"]
    MQW = {"Log12w": np.bincount(np.argmin(np.abs(np.log(FGr[:, None]) - np.log(FGr[MD["Log12"]][None, :])), axis=1), minlength=KG).astype(float)}
    assert list(MD["Log12"]) == [0, 1, 3, 5, 8, 10, 13, 15, 17, 18, 19, 20]   # as pre-specified
    # weights follow the pre-specified rule applied to the measured frequencies (ties between equidistant points are broken by the rounding of the stored values)
    print("Log12w weights:", MQW["Log12w"].astype(int).tolist())
    MLB = np.array([1.0, 1.0, -10.0, 0.5]); MUB = np.array([1e4, 1e5, -3.0, 1.0])
    def m_model(f, x):
        Rs, Rct, lq, a = x; w = 2 * np.pi * f; return Rs + Rct / (1 + Rct * 10.0 ** lq * (1j * w) ** a)
    def m_jac(f, x):
        Rs, Rct, lq, a = x; w = 2 * np.pi * f; Q = 10.0 ** lq; jwa = (1j * w) ** a; D = 1 + Rct * Q * jwa
        return np.column_stack([np.ones_like(w, dtype=complex), 1 / D ** 2, -Rct ** 2 * jwa / D ** 2 * Q * np.log(10), -Rct ** 2 * Q * jwa * np.log(1j * w) / D ** 2])
    def m_fit(f, z, qw=None):
        wg = (1.0 if qw is None else np.sqrt(qw)) / np.abs(z)
        fun = lambda x: (lambda r: np.r_[r.real, r.imag])((m_model(f, x) - z) * wg)
        jac = lambda x: (lambda J: np.vstack([J.real, J.imag]))(m_jac(f, x) * wg[:, None])
        base = np.clip(np.array([max(1.0, z.real.min()), max(10.0, z.real.max() - z.real.min()), -6.3, 0.9]), MLB + 1e-6, MUB - 1e-6); best = None
        for st in (None, (-5.0, 0.80), (-7.0, 0.97)):
            x0 = base.copy()
            if st is not None: x0[2], x0[3] = st
            r = least_squares(fun, np.clip(x0, MLB + 1e-6, MUB - 1e-6), jac=jac, bounds=(MLB, MUB), method="trf", xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=500)
            if best is None or r.cost < best.cost: best = r
        return best.x
    def m_ceff(x): return (10.0 ** x[2]) ** (1 / x[3]) * x[1] ** ((1 - x[3]) / x[3])
    def m_err(x, xr):
        p_ = np.abs(np.log(np.array([x[0], x[1], 10 ** x[2], x[3]]) / np.array([xr[0], xr[1], 10 ** xr[2], xr[3]]))); c_ = abs(np.log(m_ceff(x) / m_ceff(xr)))
        return dict(L_log=p_.mean(), L_phys=np.r_[p_[[0, 1, 3]], c_].mean())
    BASES = {"a_model": ZSTAR["modulus"], "b_measured": ZOBS, "c_M3": ZMIS["modulus"]}
    def m_task(bname, i):
        z = BASES[bname][i][G_IDX]; est = {d: m_fit(FGr[idx], z[idx], MQW.get(d)) for d, idx in MD.items()}
        return [dict(base=bname, label=i + 1, design=d, **m_err(est[d], est["Full-G"])) for d in ("Log12", "Idx12", "Log12w")]
    MRES = pd.DataFrame([r for o in Parallel(n_jobs=N_JOBS)(delayed(m_task)(b, i) for b in BASES for i in range(97)) for r in o])
    MRES.to_csv(OUT / "mechanism_test_deviations.csv", index=False)
    rngm = np.random.default_rng(CFG["MASTER_SEED"] + 7)
    def m_hl(d):
        i_, j_ = np.triu_indices(len(d)); return float(np.median((d[i_] + d[j_]) / 2))
    def m_mbb(d, b=5, B=5000 if FULL else 400):
        n = len(d); k = int(np.ceil(n / b)); est = [m_hl(np.concatenate([d[s:s + b] for s in rngm.integers(0, n - b + 1, k)])[:n]) for _ in range(B)]
        return np.percentile(est, [2.5, 97.5]), np.mean(np.array(est) >= 0)
    rows_ = []
    for bname in ("c_M3", "b_measured", "a_model"):
        W = {met: MRES[MRES.base == bname].pivot(index="label", columns="design", values=met).sort_index() for met in ("L_phys", "L_log")}
        for met, w in W.items():
            for a_, b_ in (("Idx12", "Log12"), ("Log12w", "Idx12")):
                d = (w[a_] - w[b_]).to_numpy(); (lo, hi), p1 = m_mbb(d)
                rows_.append(dict(base=bname, metric=met, comparison=f"{a_} - {b_}", HL=m_hl(d), ci_lo=lo, ci_hi=hi, p_boot_one_sided=max(p1, 1 / 5000),
                                  med_a=float(w[a_].median()), med_b=float(w[b_].median())))
    MECH = pd.DataFrame(rows_)
    conf = MECH.base.isin(["c_M3", "b_measured"]); o = MECH[conf].p_boot_one_sided.sort_values().index; run = 0
    for r_, ix in enumerate(o): run = max(run, min(1.0, (len(o) - r_) * MECH.loc[ix, "p_boot_one_sided"])); MECH.loc[ix, "p_holm"] = run
    MECH.to_csv(OUT / "mechanism_test.csv", index=False); display(MECH.round(5))
    med = MRES.groupby(["base", "design"])[["L_phys", "L_log"]].median()
    P1 = bool((med.loc["a_model"] < 1e-4).all().all())
    P2 = bool(((MECH.base == "c_M3") & (MECH.ci_hi < 0) & (MECH.p_holm < 0.05)).sum() == 4)
    P3 = bool(((MECH.base == "b_measured") & (MECH.HL < 0)).sum() == 4)
    P4 = bool(med.loc[("c_M3", "Log12"), "L_phys"] > med.loc[("b_measured", "Log12"), "L_phys"])
    MECH_SUMMARY = dict(prereg_sha256=PREREG_SHA, log12w_weights=MQW["Log12w"].astype(int).tolist(), P1_supported=P1, P2_supported=P2, P3_supported=P3, P4_supported=P4,
                        medians=med.round(6).reset_index().to_dict("records"), n_G=len(G_IDX), K=KG,
                        P3_significant_after_holm=int(((MECH.base == "b_measured") & (MECH.ci_hi < 0) & (MECH.p_holm < 0.05)).sum()))
    json.dump(MECH_SUMMARY, open(OUT / "mechanism_test.json", "w"), indent=1); print(json.dumps({k: v for k, v in MECH_SUMMARY.items() if k != "medians"}, indent=1))
    display(med.round(5))
else:
    print("protocol file not found - mechanism test skipped")

# %% [markdown]
# ## 7c. Analyses without model-derived references (exploratory)
# (i) Truth from a richer generator: each measured spectrum is refitted with two dispersions, and the truth quantities are
# spectral features (R_inf, R_p, C_app) defined without the analysis model. (ii) Out-of-design prediction on the measured spectra.

# %%
# Analyses without model-derived references (exploratory; added after the main analysis).
# (i) Generator-truth analysis: each measured spectrum is refitted with a richer two-dispersion model,
#     Rs + (R1 || CPE1) + (R2 || CPE2), whose spectrum serves as truth. The truth quantities are features of that
#     spectrum, defined without the analysis model: high-frequency limit R_inf, polarization resistance
#     R_p = Z(0) - R_inf and apparent capacitance C_app = 1 / (2 pi f_peak R_p), with f_peak the frequency of maximal -Im Z.
#     For an R || CPE branch these equal Rs, Rct and the Hsu-Mansfeld C_eff, so L_free parallels L_phys without alpha.
# (ii) Out-of-design prediction on the measured spectra: a Log16 fit predicts the 12 omitted measured frequencies;
#     its relative error there is compared with the Full28 residual at the same frequencies.
LB2 = np.array([1.0, 0.01, -10.0, 0.5, 0.01, -10.0, 0.5]); UB2 = np.array([1e4, 1e5, -2.0, 1.0, 1e5, -2.0, 1.0])
FD = np.geomspace(1.0, 1e7, 4001)   # dense grid for spectral features (beyond the measured window on both sides)
FREE_MARGIN = CFG["MARGIN"]

def model_rich(f, x):
    w = 2 * np.pi * np.asarray(f)
    return x[0] + x[1] / (1 + x[1] * 10.0 ** x[2] * (1j * w) ** x[3]) + x[4] / (1 + x[4] * 10.0 ** x[5] * (1j * w) ** x[6])

def fit_rich(z, x1):
    wgt = 1.0 / np.abs(z)
    fun = lambda x: (lambda r: np.r_[r.real, r.imag])((model_rich(F, x) - z) * wgt)
    Rs, Rct, lq, a = x1; tau1 = (Rct * 10.0 ** lq) ** (1 / a); best = None
    for frac in (0.1, 0.3):
        for tr in (0.03, 30.0):
            for a2 in (0.7, 0.9):
                R2 = frac * Rct; q2 = np.log10((tr * tau1) ** a2 / R2)
                x0 = np.clip([Rs, (1 - frac) * Rct, lq, a, R2, q2, a2], LB2 + 1e-6, UB2 - 1e-6)
                r = least_squares(fun, x0, bounds=(LB2, UB2), method="trf", x_scale="jac", **TOL)
                if best is None or r.cost < best.cost: best = r
    return best

def features(zd, r_inf, r_0):
    k = int(np.argmax(-zd.imag)); fp = FD[k]
    if 0 < k < len(FD) - 1:   # parabolic refinement of the peak in log f
        y0, y1, y2 = -zd.imag[k - 1:k + 2]; den = y0 - 2 * y1 + y2
        if den != 0: fp = float(np.exp(np.log(FD[k]) + 0.5 * (y0 - y2) / den * np.log(FD[1] / FD[0])))
    rp = r_0 - r_inf
    return np.array([r_inf, rp, 1.0 / (2 * np.pi * fp * rp)])

def feat_single(x): return features(model(FD, x), x[0], x[0] + x[1])
def feat_rich(x): return features(model_rich(FD, x), x[0], x[0] + x[1] + x[4])
def L_free(fh, ft): return float(np.mean(np.abs(np.log(fh / ft))))

IDX_FREE = {"Full28": tuple(range(NF)), "Log16": log_indices(16)}
if cached("free_reference.csv"):
    FREE = pd.read_csv(OUT / "free_reference.csv"); RICH = pd.read_csv(OUT / "rich_generator.csv"); OOD = pd.read_csv(OUT / "out_of_design.csv")
else:
    rich_rows, XR, ZR = [], [], []
    for i, l in enumerate(LABELS):
        r = fit_rich(ZOBS[i], XSTAR["modulus"][i]); x = r.x; zr = model_rich(F, x); XR.append(x); ZR.append(zr)
        m1 = np.sqrt(np.mean(np.abs(model(F, XSTAR["modulus"][i]) - ZOBS[i]) ** 2) / np.mean(np.abs(ZOBS[i]) ** 2))
        m2 = np.sqrt(np.mean(np.abs(zr - ZOBS[i]) ** 2) / np.mean(np.abs(ZOBS[i]) ** 2))
        ft = feat_rich(x); fs = feat_single(XSTAR["modulus"][i])
        rich_rows.append(dict(label=l, Rs=x[0], R1=x[1], log10Q1=x[2], a1=x[3], R2=x[4], log10Q2=x[5], a2=x[6],
                              misfit_single=m1, misfit_rich=m2, R_inf=ft[0], R_p=ft[1], C_app=ft[2],
                              L_free_single_vs_rich=L_free(fs, ft)))
    RICH = pd.DataFrame(rich_rows); XR = np.array(XR); ZR = np.array(ZR)

    def free_task(i, l, scen, rep):
        z = ZR[i] if scen == "N0" else perturb(l, scen, rep, ZR[i], stream=7)
        ft = feat_rich(XR[i]); out = []
        for d, idx in IDX_FREE.items():
            idx = list(idx); r = fit(F[idx], z[idx])
            out.append(dict(label=l, scen=scen, rep=rep, design=d, L_free=L_free(feat_single(r.x), ft),
                            e_Rinf=abs(np.log(r.x[0] / ft[0])), e_Rp=abs(np.log(feat_single(r.x)[1] / ft[1])),
                            e_Capp=abs(np.log(feat_single(r.x)[2] / ft[2]))))
        return out
    tasks = [(i, l, "N0", 0) for i, l in enumerate(LABELS)] + \
            [(i, l, s, k) for s in ("N1", "N2") for i, l in enumerate(LABELS) for k in range(CFG["R"])]
    res = Parallel(n_jobs=N_JOBS, batch_size=16)(delayed(free_task)(*t) for t in tasks)
    FREE = pd.DataFrame([row for rr in res for row in rr])

    ood_rows = []
    for i, l in enumerate(LABELS):
        idx = list(IDX_FREE["Log16"]); om = [j for j in range(NF) if j not in idx]
        r16 = fit(F[idx], ZOBS[i][idx]); x28 = XSTAR["modulus"][i]
        rel = lambda x: np.abs(model(F[om], x) - ZOBS[i][om]) / np.abs(ZOBS[i][om])
        ood_rows.append(dict(label=l, pred_err_Log16=float(np.sqrt(np.mean(rel(r16.x) ** 2))),
                             resid_Full28=float(np.sqrt(np.mean(rel(x28) ** 2)))))
    OOD = pd.DataFrame(ood_rows)
    RICH.to_csv(OUT / "rich_generator.csv", index=False); FREE.to_csv(OUT / "free_reference.csv", index=False)
    OOD.to_csv(OUT / "out_of_design.csv", index=False)
    for n_ in ("free_reference.csv", "rich_generator.csv", "out_of_design.csv"): mark(n_)

# Statistics (spectrum = unit; local generator so that earlier results are unaffected)
RNG_FREE = np.random.default_rng(np.random.SeedSequence([CFG["MASTER_SEED"], 7]))
def f_boot(d, block=CFG["BLOCK"]):
    n = len(d); nb = int(np.ceil(n / block)); est = np.empty(CFG["NBOOT"])
    for b in range(CFG["NBOOT"]):
        st = RNG_FREE.integers(0, n - block + 1, nb); est[b] = hl(d[np.concatenate([np.arange(s, s + block) for s in st])[:n]])
    return np.percentile(est, [2.5, 97.5])
def f_perm(d, block=CFG["BLOCK"]):
    n = len(d); blk = np.arange(n) // block; nb = blk.max() + 1; i, j = np.triu_indices(n); t0 = abs(np.median((d[i] + d[j]) / 2))
    s = RNG_FREE.choice([-1.0, 1.0], size=(CFG["NPERM"], nb))[:, blk] * d
    return (1 + np.sum(np.abs(np.median((s[:, i] + s[:, j]) / 2, axis=1)) >= t0 - 1e-15)) / (1 + CFG["NPERM"])

PS = FREE.groupby(["label", "scen", "design"])[["L_free", "e_Rinf", "e_Rp", "e_Capp"]].median().reset_index()
free_rows = []
for sc in ("N0", "N1", "N2"):
    a = PS[(PS.scen == sc) & (PS.design == "Log16")].sort_values("label"); b = PS[(PS.scen == sc) & (PS.design == "Full28")].sort_values("label")
    d = a.L_free.to_numpy() - b.L_free.to_numpy(); ci = f_boot(d)
    free_rows.append(dict(scen=sc, med_Log16=a.L_free.median(), med_Full28=b.L_free.median(), HL=hl(d), ci_lo=ci[0], ci_hi=ci[1],
                          p_perm=f_perm(d) if np.any(np.abs(d) > 0) else 1.0, noninferior=bool(ci[1] < FREE_MARGIN),
                          **{f"med_{c}_{dn}": PS[(PS.scen == sc) & (PS.design == dn)][c].median() for c in ("e_Rinf", "e_Rp", "e_Capp") for dn in ("Log16", "Full28")}))
FREE_CMP = pd.DataFrame(free_rows)
o = OOD.sort_values("label"); d_ood = (o.pred_err_Log16 - o.resid_Full28).to_numpy(); ci_ood = f_boot(d_ood)
FREE_KEY = dict(
    rich_misfit_median=float(RICH.misfit_rich.median()), single_misfit_median=float(RICH.misfit_single.median()),
    rich_misfit_range=[float(RICH.misfit_rich.min()), float(RICH.misfit_rich.max())],
    single_vs_rich_Lfree_median=float(RICH.L_free_single_vs_rich.median()),
    comparisons=FREE_CMP.to_dict(orient="records"),
    ood=dict(pred_err_Log16_median=float(o.pred_err_Log16.median()), resid_Full28_median=float(o.resid_Full28.median()),
             HL=float(hl(d_ood)), ci=[float(ci_ood[0]), float(ci_ood[1])], max_diff=float(d_ood.max())))
FREE_CMP.to_csv(OUT / "free_reference_comparisons.csv", index=False)
json.dump(FREE_KEY, open(OUT / "free_reference.json", "w"), indent=1, default=float)
print(FREE_CMP.round(5).to_string()); print(json.dumps({k: v for k, v in FREE_KEY.items() if k != "comparisons"}, indent=1, default=float))

# %% [markdown]
# ## 8. Export: LaTeX tables and key numbers for writing Results/Discussion

# %%
def pv(p): return "$<$0.001" if p < 0.001 else f"{p:.3f}"
def tex_cmp(df, caption, label, fname):
    L = [r"\begin{table}[!htbp]", rf"\caption{{{caption}}}\label{{{label}}}", r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}lllrrrrcrr@{}}\toprule",
         r"Set & Comparison & Scen. & $n$ & Median A & Median B & HL & 95\,\% CI & $p_{\rm block}$ & $p_{\rm Holm}$ \\\midrule"]
    fam = {"med_L": r"$L_{\log}$", "med_LnoQ": r"$L_{\rm noQ}$", "med_Lphys": r"$L_{\rm phys}$", "alpha<=1.1": r"$\alpha\le1.1$"}
    for _, r in df.iterrows():
        L.append(f"{fam.get(r.family, r.family).replace('_', ' ')} & {r.comparison} & {r.scen} & {r.n} & {r.med_a:.4f} & {r.med_b:.4f} & {r.HL:.4f} & "
                 f"[{r.ci_lo:.4f}, {r.ci_hi:.4f}] & {pv(r.p_block)} & {pv(r.p_holm)} \\\\")
    L.append(r"\bottomrule\end{tabular}\end{table}"); (OUT / "tables" / fname).write_text("\n".join(L))
tex_cmp(CMP[CMP.role.isin(["primary", "secondary-endpoint", "robustness"])], "Log16 versus Full28: primary endpoint, secondary endpoints and robustness scenarios.", "tab:res-primary", "tab_primary.tex")
tex_cmp(CMP[CMP.role == "secondary"], "Trained designs versus Log16 and Full28, pooled by fold family.", "tab:res-designs", "tab_designs.tex")
tex_cmp(CMP[CMP.role == "sensitivity"], "Sensitivity analyses of the primary comparison.", "tab:res-sensitivity", "tab_sensitivity.tex")
tex_cmp(CMP[CMP.role == "kcurve"], "K-curve: Log-K versus Full28 and pseudo-Bayesian D-opt-K versus Log-K (session folds pooled).", "tab:res-kcurve", "tab_kcurve.tex")

def row(role, comp, scen, metric="med_L", family=None):
    q = CMP[(CMP.role == role) & (CMP.comparison == comp) & (CMP.scen == scen) & (CMP.metric == metric)]
    if family is not None: q = q[q.family == family]
    r = q.iloc[0]; return {k: (float(r[k]) if isinstance(r[k], (float, np.floating)) else (bool(r[k]) if isinstance(r[k], (bool, np.bool_)) else r[k]))
                            for k in ("n", "med_a", "med_b", "HL", "ci_lo", "ci_hi", "p_block", "p_holm", "p_wilcoxon", "NI_0.02")}
KEY = dict(config={k: v for k, v in CFG.items() if k != "GA"} | {"GA": CFG["GA"]}, data=data_audit, noise=noise,
           pseudo_reference=dict(nrmse_range=[float(m.nrmse.min()), float(m.nrmse.max())], Rct_range=[float(m.Rct.min()), float(m.Rct.max())],
                                 alpha_range=[float(m.alpha.min()), float(m.alpha.max())], all_converged=bool(m.status.gt(0).all()), at_bound=int(m.at_bound.sum())),
           misspecification=dict(misfit_range=[float(MIS.misfit_nrmse.min()), float(MIS.misfit_nrmse.max())], misfit_median=float(MIS.misfit_nrmse.median())),
           primary={sc: row("primary", "Log16 - Full28", sc) for sc in ("N1", "N2", "N3")},
           secondary_endpoints={met: {sc: row("secondary-endpoint", "Log16 - Full28", sc, met) for sc in ("N1", "N2", "N3")} for met in ("med_LnoQ", "med_Lphys")},
           robustness={sc: {met: row("robustness", "Log16 - Full28", sc, met) for met in ("med_L", "med_Lphys")} for sc in ("R3", "M3")},
           trained_vs_log16_significant=sec[(sec.sig) & sec.comparison.str.endswith("Log16")][["family", "comparison", "scen", "HL", "p_holm"]].round(4).to_dict("records"),
           trained_better_than_log16_any=bool(((sec.comparison.str.endswith("Log16")) & (sec.sig) & (sec.HL < 0)).any()),
           neighbour_variability=NEIGH, acquisition_time=TIME_SUM.round(4).to_dict("records"),
           provider_agreement=(PROVIDER.to_dict("records") if PROVIDER is not None else None), runtime_min=(time.time() - T0) / 60)
json.dump(KEY, open(OUT / "key_numbers.json", "w"), indent=1, default=float)
print(json.dumps({k: KEY[k] for k in ("primary", "trained_better_than_log16_any")}, indent=1, default=float))

# %%
# Provenance
prov = dict(mode=MODE, python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__,
            matplotlib=matplotlib.__version__, cores=os.cpu_count(), runtime_min=round((time.time() - T0) / 60, 1),
            n_refits=int(len(REP)), outputs=sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*") if p.is_file()))
json.dump(prov, open(OUT / "provenance.json", "w"), indent=1); print(json.dumps(prov, indent=1))
