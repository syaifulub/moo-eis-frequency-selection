"""Summarises the optimizer comparison written by algo_cmp_job.py (Table 6): hypervolume and IGD+ against the union front of each
problem, share of the union front, and held-out deviation of the bias-priority selections for each reference design."""
import os
from pathlib import Path
exec((Path(__file__).resolve().parents[1]/'src'/'moo_lib.py').read_text())
from pymoo.indicators.hv import HV
from pymoo.indicators.igd_plus import IGDPlus
AL = ["NSGA-II", "NSGA-III", "SMS-EMOA", "MOPSO", "MOGWO"]
key = lambda X: set(map(bytes, np.ascontiguousarray(np.asarray(X).astype(np.int8))))
METAF = {"lung28": C/'val_lung_SAb/grid28_B2.pkl', "lungG": C/'val_lung_SAb/gridG_B2.pkl', "airway": C/'airway_SRb/X2.pkl', "chip": C/'soton_SRb/16HBE.pkl'}
MA = pd.read_pickle(C/'airway_meta.pkl'); ZA = np.load(C/'airway_Z.npy'); FA = np.load(C/'airway_F.npy')
MS3 = pd.read_pickle(C/'soton_meta.pkl'); Z3 = np.load(C/'soton_Z.npy'); F3 = np.load(C/'soton_F.npy')

def analyse(pn):
    R = {(a, s): pickle.load(open(C/f'algo_cmp/{pn}_{a}_{s}.pkl', 'rb')) for a in AL for s in (1, 2, 3)}
    allF = np.vstack([r['F'] for r in R.values()]); allX = np.vstack([r['X'] for r in R.values()])
    nd = NonDominatedSorting().do(allF, only_non_dominated_front=True); RF = allF[nd]
    ideal, nadir = RF.min(0), RF.max(0); nz = lambda X: (X-ideal)/(nadir-ideal)
    hv = HV(ref_point=np.full(3, 1.1)); igd = IGDPlus(nz(RF))
    rows = [dict(problem=pn, algorithm=a, seed=s, hv=hv(nz(r['F'])), igd_plus=igd(nz(r['F'])), n_front=len(r['F']), n_evals=r['n_evals'], secs=r['secs']) for (a, s), r in R.items()]
    RK = key(allX[nd]); share = {a: len(RK & key(np.vstack([R[(a, s)]['X'] for s in (1, 2, 3)])))/len(RK) for a in AL}
    return pd.DataFrame(rows), share

def setup(pn):
    if pn.startswith("lung"):
        gidx = np.arange(NF) if pn == "lung28" else G_IDX; tr, te = FOLDS["B2"]
        P = precompute_Z(F[gidx], [ZOBS[l-1][gidx] for l in tr]); P["bgroups"] = np.array([SESSION(l) for l in tr]); P["robust"] = False
        f = F[gidx]; Zt = [ZOBS[l-1][gidx] for l in te]; Xr = np.array([fit_design(f, z, np.ones(len(f))) for z in Zt]); units = np.array(te)
    elif pn == "airway":
        t = MA[MA.qc & (MA.block != "X2")].sort_values(["unit", "sweep"]); t = t[t.groupby("unit").cumcount() % 20 == 0]
        P = precompute_Z(FA, [ZA[i] for i in t.index]); P["tmodel"] = ("cycle", NC, T0); P["bgroups"] = t.experiment.astype("category").cat.codes.to_numpy(); P["robust"] = True
        te = MA[MA.usable & (MA.block == "X2")].sort_values(["unit", "sweep"]); te = te[te.groupby("unit").cumcount() % 8 == 0]
        f = FA; Zt = [ZA[i] for i in te.index]; Xr = te[["Rs", "Rct", "log10Q", "alpha"]].to_numpy(float); units = te.unit.to_numpy()
    else:
        trq = MS3[MS3.qc & (MS3.cell != "16HBE")]; t = trq[trq.groupby("unit").cumcount() % 15 == 0]
        P = precompute_Z(F3, [Z3[i] for i in t.index]); P["tmodel"] = ("cycle", NC, T0); P["bgroups"] = t.unit.astype("category").cat.codes.to_numpy(); P["robust"] = True
        te = MS3[MS3.usable & (MS3.cell == "16HBE")]; te = te[te.groupby("unit").cumcount() % 8 == 0]
        f = F3; Zt = [Z3[i] for i in te.index]; Xr = te[["Rs", "Rct", "log10Q", "alpha"]].to_numpy(float); units = te.unit.to_numpy()
    return P, f, Zt, Xr, units

def pick_bias(Wf, Ff, P, wref):
    fb = objectives2(P, wref)[0]; ok = (Ff[:, 0] <= fb[0]+1e-12) & (Ff[:, 1] <= fb[1]+1e-12)
    return None if not ok.any() else np.where(ok)[0][np.argmin(Ff[ok, 2])]

def heldout_dev(f, Zt, Xr, units, w):
    d = np.array([Lphys(fit_design(f, z, w), x) for z, x in zip(Zt, Xr)])
    return float(pd.Series(d).groupby(units).median().median())

def downstream(pn):
    P, f, Zt, Xr, units = setup(pn); m = pickle.load(open(METAF[pn], 'rb'))['meta']
    B = {r.design: np.array([float(v) for v in r.w.split(",")]) for r in m[(m.kind == "baseline") & ~m.design.str.startswith("Full")].itertuples()}
    rows = []; cache = {}
    for a in AL + ["reference"]:
        if a != "reference":
            runs = [pickle.load(open(C/f'algo_cmp/{pn}_{a}_{s}.pkl', 'rb')) for s in (1, 2, 3)]; Wf, Ff = pooled_front([(r['X'], r['F']) for r in runs])
        for nm, wb in B.items():
            if a == "reference": w = wb
            else:
                j = pick_bias(Wf, Ff, P, wb)
                if j is None: continue
                w = Wf[j].astype(float)
            k = w.tobytes()
            if k not in cache: cache[k] = heldout_dev(f, Zt, Xr, units, w)
            fp = objectives2(P, w)[0]; rows.append(dict(problem=pn, algorithm=a, ref=nm, time=fp[0], prec_pred=fp[1], bias_pred=fp[2], dev_heldout=cache[k]))
    return pd.DataFrame(rows)

S, RUNS, PICKS = [], [], []
for pn in ("lung28", "lungG", "airway", "chip"):
    df, share = analyse(pn); D = downstream(pn); RUNS.append(df); PICKS.append(D)
    hv0 = df[df.algorithm == "NSGA-II"].hv.mean(); Dr = D[D.algorithm == "reference"].set_index("ref").dev_heldout; D0 = D[D.algorithm == "NSGA-II"].set_index("ref").dev_heldout
    for a in AL:
        g = df[df.algorithm == a]; Da = D[D.algorithm == a].set_index("ref").dev_heldout; common = Da.index.intersection(D0.index)
        S.append(dict(problem=pn, algorithm=a, hv_mean=g.hv.mean(), hv_min=g.hv.min(), hv_max=g.hv.max(), hv_vs_nsga2_pct=100*(g.hv.mean()/hv0-1),
                      igd_plus=g.igd_plus.mean(), front_share=share[a], n_picks=len(Da), dev_median=Da.median(),
                      n_better_than_ref=int((Da < Dr.loc[Da.index]-1e-12).sum()), n_worse_than_ref=int((Da > Dr.loc[Da.index]+1e-12).sum()),
                      dev_ratio_vs_nsga2=float(np.median(Da.loc[common]/D0.loc[common]))))
pd.DataFrame(S).to_csv('optimizer_comparison_summary.csv', index=False); pd.concat(PICKS).to_csv('optimizer_comparison_picks.csv', index=False); pd.concat(RUNS).to_csv('optimizer_comparison_runs.csv', index=False)
