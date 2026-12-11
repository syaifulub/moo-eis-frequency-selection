
import os
from pathlib import Path
exec((Path(__file__).resolve().parents[1]/'src'/'moo_lib.py').read_text())
from scipy.stats import spearmanr
FAM = {"B1": "out-of-regime", "B2": "blocked", "B3": "blocked", "F1": "forward", "F2": "forward", "F3": "forward", "P1": "session", "P2": "session", "P3": "session"}
def load_lung():
    Rs, Ms = [], []
    for f in sorted((C/'val_lung').glob("*.pkl")):
        d = pickle.load(open(f, "rb")); Rs.append(d["R"]); Ms.append(d["meta"])
    R = pd.concat(Rs, ignore_index=True); M = pd.concat(Ms, ignore_index=True)
    R["family"] = R.fold.map(FAM); M["family"] = M.fold.map(FAM); return R, M
def lung_design_summary(R, M):
    s = R.groupby(["grid", "fold", "design"]).agg(bias_real=("bias_phys", "median"), prec_real=("prec_phys", "median"), bias_log_real=("bias_log", "median"), prec_log_real=("prec_log", "median")).reset_index()
    return M.merge(s, on=["grid", "fold", "design"])
def transfer(S, unit_cols):
    out = []
    for key, d in S.groupby(unit_cols):
        d = d[d.design.str.startswith("Full") == False]
        out.append(dict(zip(unit_cols, key if isinstance(key, tuple) else (key,)), n=len(d),
                        rho_prec=spearmanr(d.prec_pred, d.prec_real).correlation, rho_bias=spearmanr(d.bias_pred, d.bias_real).correlation,
                        rho_bias_test=spearmanr(d.bias_pred_test, d.bias_real).correlation,
                        ratio_prec=float(np.median(d.prec_real/d.prec_pred)), ratio_bias=float(np.median(d.bias_real[d.bias_real > 1e-6]/d.bias_pred[d.bias_real > 1e-6]))))
    return pd.DataFrame(out)
def dominance(S, prec="prec_real", bias="bias_real", by=("grid", "fold")):
    rows = []
    for key, d in S.groupby(list(by)):
        moo = d[d.kind.isin(["front", "pick"])]
        for r in d[d.kind == "baseline"].itertuples():
            pr, bi = getattr(r, prec), getattr(r, bias)
            dm = (moo.time <= r.time+1e-12) & (moo[prec] <= pr) & (moo[bias] <= bi) & ((moo.time < r.time-1e-12) | (moo[prec] < pr) | (moo[bias] < bi))
            rows.append(dict(zip(by, key), design=r.design, K=r.K, weighted=r.weighted, time=r.time, prec=pr, bias=bi, n_dominating=int(dm.sum())))
    return pd.DataFrame(rows)
def lung_matched(R, M):
    rows = []
    for g in R.grid.unique():
        for fam in ["blocked", "forward", "session", "out-of-regime"]:
            Mf = M[(M.grid == g) & (M.family == fam) & (M.kind == "pick")]
            for ref in sorted(Mf.ref.unique()):
                A, B, ta, tb, ka, wa = [], [], [], [], [], []
                for fo in sorted(Mf[Mf.ref == ref].fold.unique()):
                    a = R[(R.grid == g) & (R.fold == fo) & (R.design == f"MOO@{ref}")].sort_values("label")
                    b = R[(R.grid == g) & (R.fold == fo) & (R.design == ref)].sort_values("label")
                    A.append(a); B.append(b)
                    mm = M[(M.grid == g) & (M.fold == fo)].set_index("design"); ta.append(mm.loc[f"MOO@{ref}", "time"]); tb.append(mm.loc[ref, "time"])
                    ka.append(int(mm.loc[f"MOO@{ref}", "K"])); wa.append(bool(mm.loc[f"MOO@{ref}", "weighted"]))
                A = pd.concat(A); B = pd.concat(B); n_folds_ref = M[(M.grid == g) & (M.family == fam) & (M.design == ref)].fold.nunique()
                for met in ("prec_phys", "bias_phys"):
                    d = A[met].to_numpy()-B[met].to_numpy(); ci = mbb_ci(d)
                    rows.append(dict(grid=g, family=fam, reference=ref, metric=met, folds_with_pick=len(ta), folds_total=n_folds_ref, n=len(d),
                                     time_ref=float(np.mean(tb)), time_moo=float(np.mean(ta)), K_moo=",".join(map(str, ka)), weighted_moo=any(wa),
                                     ref_median=float(np.median(B[met])), moo_median=float(np.median(A[met])), HL=hl(d), lo=ci[0], hi=ci[1], p=block_perm_p(d)))
    T = pd.DataFrame(rows); T["p_holm"] = np.nan
    for key, idx in T.groupby(["grid", "family", "metric"]).groups.items(): T.loc[idx, "p_holm"] = holm(T.loc[idx, "p"].to_numpy())
    return T
def load_airway(folder="airway_moo"):
    Rs, Ms = [], []
    for f in sorted((C/folder).glob("X*.pkl")):
        d = pickle.load(open(f, "rb")); Rs.append(d["R"]); Ms.append(d["meta"])
    return pd.concat(Rs, ignore_index=True), pd.concat(Ms, ignore_index=True)
def airway_summary(R, M):
    u = R.groupby(["block", "design", "unit"])[["dev_phys", "rep_phys", "dev_log", "rep_log"]].median().reset_index()
    s = u.groupby(["block", "design"])[["dev_phys", "rep_phys", "dev_log", "rep_log"]].median().reset_index()
    return M.merge(s, on=["block", "design"]), u
def airway_matched(U, M):
    rows = []
    picks = M[M.kind == "pick"]
    for ref in sorted(picks.ref.unique()):
        blocks = sorted(picks[picks.ref == ref].block.unique()); A, B = [], []
        for b in blocks:
            A.append(U[(U.block == b) & (U.design == f"MOO@{ref}")].set_index("unit")); B.append(U[(U.block == b) & (U.design == ref)].set_index("unit"))
        A = pd.concat(A); B = pd.concat(B).loc[A.index]
        mm = M.set_index(["block", "design"])
        ta = np.mean([mm.loc[(b, f"MOO@{ref}"), "time"] for b in blocks]); tb = np.mean([mm.loc[(b, ref), "time"] for b in blocks])
        for met in ("dev_phys", "rep_phys"):
            d = A[met].to_numpy()-B[met].to_numpy(); ci = iid_ci(d)
            rng = np.random.default_rng(3); obs = abs(hl(d)); pp = (1+sum(abs(hl(d*rng.choice([-1, 1], len(d)))) >= obs-1e-15 for _ in range(5000)))/5001
            rows.append(dict(reference=ref, metric=met, blocks=len(blocks), n_files=len(d), time_ref=tb, time_moo=ta, ref_median=float(np.median(B[met])), moo_median=float(np.median(A[met])),
                             HL=hl(d), lo=ci[0], hi=ci[1], p=pp))
    T = pd.DataFrame(rows); T["p_holm"] = np.nan
    for met, idx in T.groupby("metric").groups.items(): T.loc[idx, "p_holm"] = holm(T.loc[idx, "p"].to_numpy())
    return T
