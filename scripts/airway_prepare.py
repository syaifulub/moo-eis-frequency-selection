"""Rebuild data/derived/airway_{meta.pkl,Z.npy,F.npy,gid.npy,gdur.npy} from the raw Nova exports.

Usage:
    git clone https://github.com/chien0507/memResolvedEEIS /path/to/memResolvedEEIS
    git -C /path/to/memResolvedEEIS checkout 8c80de5e20a88f04f47a5612d289698ed96b724e
    MEM_REPO=/path/to/memResolvedEEIS python -I scripts/airway_prepare.py

Outputs go to $AIRWAY_OUT (default: work/). Steps:
  1. read every 29-point sweep of the Apical/Basal/LPS experiments (one Nova *_freq file = one insert = one unit);
  2. fit the full 29-point grid with the R-(R||CPE) model of src/eis_notebook_src.py (same bounds and starts);
  3. QC = finite & solver status > 0 & no parameter at a bound & NRMSE <= 0.15;
  4. blocks X1/X2/X3 = date-sorted experiments split 5/5/4;
  5. prev_i/next_i = neighbouring sweeps of the same file (NaN at the ends); usable = QC of the sweep and both neighbours;
  6. instrument time groups (gid) and their median durations (gdur) from the Nova time column.
"""
import os, re, glob
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
# model, fit and at_bound (with LB, UB, STARTS) from the shared source; the lung workbook is not needed here
_SRC = (ROOT/'src'/'eis_notebook_src.py').read_text().splitlines(); MODE = "full"
for _a, _b in ((33, 55), (125, 167)): exec("\n".join(_SRC[_a-1:_b]), globals())

MEM = Path(os.environ.get("MEM_REPO", "memResolvedEEIS"))
assert MEM.is_dir(), f"memResolvedEEIS not found at {MEM}; set MEM_REPO"
OUTP = Path(os.environ.get("AIRWAY_OUT", str(Path(os.environ.get("MOO_WORK", ROOT/'work'))))); OUTP.mkdir(parents=True, exist_ok=True)

def read_nova(path):
    L = open(path, encoding="utf-8-sig", errors="replace").read().replace("\r", "").split("\n")
    hdr = [i for i, l in enumerate(L) if l.startswith("Time (s)")]; out = []
    for k, h in enumerate(hdr):
        end = hdr[k + 1] - 1 if k + 1 < len(hdr) else len(L)
        a = np.array([[float(x) if x else np.nan for x in l.split("\t")[:4]] for l in L[h + 1:end] if re.match(r"^[-\d.eE+]+\t", l)])
        if len(a): out.append(a)
    return out

rows, Zs, Ts, FG = [], [], [], None
for d in sorted(d for d in glob.glob(str(MEM/"2*")) if re.search(r"(Apical|Basal|LPS)Exp", d)):
    for fpath in sorted(glob.glob(f"{d}/*_freq")):
        for s, a in enumerate(read_nova(fpath)):
            if len(a) != 29: continue
            o = np.argsort(a[:, 1]); fq = a[o, 1]
            if FG is None: FG = fq
            assert np.allclose(fq, FG), fpath
            Zs.append(a[o, 2] - 1j*a[o, 3]); Ts.append(a[o, 0])
            rows.append(dict(experiment=Path(d).name, file=Path(fpath).name, unit=f"{Path(d).name}/{Path(fpath).name}", sweep=s))
M = pd.DataFrame(rows); Z = np.array(Zs); T = np.array(Ts)
valid = np.isfinite(Z).all(1) & (np.abs(Z) > 0).all(1)

def fit_one(z):
    r = fit(FG, z); x = r.x
    return x, r.status, bool(at_bound(x)), float(np.sqrt(np.mean(np.abs(model(FG, x) - z)**2)/np.mean(np.abs(z)**2)))
from joblib import Parallel, delayed
res = Parallel(n_jobs=int(os.environ.get("N_JOBS", "-1")), batch_size=64)(delayed(fit_one)(Z[i]) for i in np.where(valid)[0])
X = np.full((len(M), 4), np.nan); st = np.zeros(len(M), int); ab = np.ones(len(M), bool); nr = np.full(len(M), np.nan)
for i, (x, s_, b_, n_) in zip(np.where(valid)[0], res): X[i], st[i], ab[i], nr[i] = x, s_, b_, n_
M[["Rs", "Rct", "log10Q", "alpha"]] = X; M["nrmse"] = nr
M["qc"] = valid & (st > 0) & ~ab & (nr <= 0.15)

EXPS = sorted(M.experiment.unique())
BLK = {e: ("X1" if k < 5 else "X2" if k < 10 else "X3") for k, e in enumerate(EXPS)}
M["block"] = M.experiment.map(BLK)
same_prev = M.unit.shift(1) == M.unit; same_next = M.unit.shift(-1) == M.unit
M["prev_i"] = np.where(same_prev, M.index - 1, np.nan); M["next_i"] = np.where(same_next, M.index + 1, np.nan)
M["usable"] = M.qc & (M.qc.shift(1, fill_value=False) & same_prev) & (M.qc.shift(-1, fill_value=False) & same_next)

# instrument time groups: frequencies that Nova stamps with the same time share one measurement group;
# gid = order of the group's time stamp within the sweep (0 = measured first, the highest frequencies)
lab = pd.Series([tuple(np.unique(np.round(t - t.min(), 3), return_inverse=True)[1].ravel()) for t in T])
gid = np.array(lab.mode().iloc[0]); NG = gid.max() + 1
S = np.array([[t[gid == g].min() for g in range(NG)] for t in T])            # start time of each group
nxt = np.r_[S[1:, 0], np.nan]; last = np.where(same_next, nxt - S[:, -1], np.nan)  # last group ends where the next sweep starts
q = M.qc.to_numpy()
gdur = np.r_[np.median(np.diff(S, axis=1)[q], 0), np.nanmedian(last[q])]    # median over QC sweeps, seconds

M.to_pickle(OUTP/'airway_meta.pkl'); np.save(OUTP/'airway_Z.npy', Z); np.save(OUTP/'airway_F.npy', FG)
np.save(OUTP/'airway_gid.npy', gid); np.save(OUTP/'airway_gdur.npy', gdur)
print(M.groupby("block").agg(experiments=("experiment", "nunique"), units=("unit", "nunique"), sweeps=("qc", "size"), qc=("qc", "sum"), usable=("usable", "sum")))
print("gid", gid.tolist()); print("gdur (s)", np.round(gdur, 3).tolist())
