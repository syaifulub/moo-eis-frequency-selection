"""Held-out evaluation for the optimizer comparison on every fold and block.
For each problem and optimizer: front quality (hypervolume, IGD+ against the union front of the problem) per seed, and, for each
reference design, the bias-priority selection from the optimizer's pooled front (three seeds), refitted on every held-out unit.
Writes algo_cmp_front_quality.csv and algo_cmp_heldout_units.csv (one row per problem, design source, reference, held-out sweep)."""
import os, sys
from pathlib import Path
exec((Path(__file__).resolve().parents[1]/'src'/'moo_lib.py').read_text())
exec((ROOT/'scripts'/'algo_cmp_job_all.py').read_text().split("\nif __name__")[0])
from pymoo.indicators.hv import HV
from pymoo.indicators.igd_plus import IGDPlus
from joblib import Parallel, delayed
AL = ["NSGA-II", "NSGA-III", "SMS-EMOA", "MOPSO", "MOGWO"]
ALLP = ["lung28", "lungG", "airway", "chip"] + PROBLEMS
key = lambda X: set(map(bytes, np.ascontiguousarray(np.asarray(X).astype(np.int8))))

def meta_file(pn):
    if pn.startswith("lung"):
        g, _, fo = pn.partition("_"); return C/f'val_lung_SAb/{("grid28" if g == "lung28" else "gridG")}_{fo or "B2"}.pkl'
    if pn.startswith("airway"): return C/f'airway_SRb/{pn.partition("_")[2] or "X2"}.pkl'
    if pn in ("chip", "chip_Caco2"): return C/f'soton_SRb/{"16HBE" if pn == "chip" else "Caco2"}.pkl'
    return C/f'soton_SRwb/{pn.partition("_")[2]}.pkl'

def heldout(pn):
    """Held-out sweeps: frequencies, spectra, full-grid reference estimates, unit labels and sweep ids."""
    if pn.startswith("lung"):
        g, _, fo = pn.partition("_"); gidx = np.arange(NF) if g == "lung28" else G_IDX; te = FOLDS[fo or "B2"][1]; f = F[gidx]
        Zt = [ZOBS[l-1][gidx] for l in te]; Xr = np.array([fit_design(f, z, np.ones(len(f))) for z in Zt]); return f, Zt, Xr, np.array(te), np.array(te)
    if pn.startswith("airway"):
        b = pn.partition("_")[2] or "X2"; te = MA[MA.usable & (MA.block == b)].sort_values(["unit", "sweep"]); te = te[te.groupby("unit").cumcount() % 8 == 0]
        return FA, [ZA[i] for i in te.index], te[["Rs", "Rct", "log10Q", "alpha"]].to_numpy(float), te.unit.to_numpy(), te.index.to_numpy()
    if pn in ("chip", "chip_Caco2"):
        test = "16HBE" if pn == "chip" else "Caco2"; te = MS3[MS3.usable & (MS3.cell == test)]
    else:
        te = MS3[MS3.usable & MS3.unit.isin(BLK[pn.partition("_")[2]])]
    te = te[te.groupby("unit").cumcount() % 8 == 0]
    return F3, [Z3[i] for i in te.index], te[["Rs", "Rct", "log10Q", "alpha"]].to_numpy(float), te.unit.to_numpy(), te.index.to_numpy()

def pick_bias(Wf, Ff, P, wref):
    fb = objectives2(P, wref)[0]; ok = (Ff[:, 0] <= fb[0]+1e-12) & (Ff[:, 1] <= fb[1]+1e-12)
    return None if not ok.any() else np.where(ok)[0][np.argmin(Ff[ok, 2])]

def evaluate(pn):
    R = {(a, s): pickle.load(open(OUT/f'{pn}_{a}_{s}.pkl', 'rb')) for a in AL for s in (1, 2, 3)}
    allF = np.vstack([r['F'] for r in R.values()]); allX = np.vstack([r['X'] for r in R.values()])
    nd = NonDominatedSorting().do(allF, only_non_dominated_front=True); RF = allF[nd]
    ideal, nadir = RF.min(0), RF.max(0); nz = lambda X: (X-ideal)/(nadir-ideal); hv = HV(ref_point=np.full(3, 1.1)); igd = IGDPlus(nz(RF))
    RK = key(allX[nd])
    FQ = [dict(problem=pn, algorithm=a, seed=s, hv=hv(nz(r['F'])), igd_plus=igd(nz(r['F'])), n_front=len(r['F']), n_evals=r['n_evals'], secs=r['secs'],
               share=len(RK & key(r['X']))/len(RK)) for (a, s), r in R.items()]
    P, _ = problem(pn); f, Zt, Xr, units, sid = heldout(pn); m = pickle.load(open(meta_file(pn), 'rb'))['meta']
    B = {r.design: np.array([float(v) for v in r.w.split(",")]) for r in m[(m.kind == "baseline") & ~m.design.str.startswith("Full")].itertuples()}
    D = {}
    for a in AL:
        Wf, Ff = pooled_front([(R[(a, s)]['X'], R[(a, s)]['F']) for s in (1, 2, 3)])
        for nm, wb in B.items():
            j = pick_bias(Wf, Ff, P, wb)
            if j is not None: D[(a, nm)] = Wf[j].astype(float)
    for nm, wb in B.items(): D[("reference", nm)] = wb
    cache = {}; rows = []
    for (a, nm), w in D.items():
        k = w.tobytes()
        if k not in cache: cache[k] = np.array([Lphys(fit_design(f, z, w), x) for z, x in zip(Zt, Xr)])
        for u, i, d in zip(units, sid, cache[k]): rows.append((pn, a, nm, u, i, d))
    return pd.DataFrame(FQ), pd.DataFrame(rows, columns=["problem", "algorithm", "ref", "unit", "sweep", "dev"])

if __name__ == "__main__":
    res = Parallel(n_jobs=2, verbose=0)(delayed(evaluate)(pn) for pn in ALLP)
    pd.concat([r[0] for r in res]).to_csv(C/'algo_cmp_front_quality.csv', index=False)
    pd.concat([r[1] for r in res]).to_csv(C/'algo_cmp_heldout_units.csv', index=False)
    print("done", len(res))
