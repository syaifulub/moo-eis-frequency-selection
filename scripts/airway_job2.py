
import os
from pathlib import Path
exec((Path(__file__).resolve().parents[1]/'src'/'moo_lib.py').read_text())
from joblib import Parallel, delayed
VARS = os.environ.get("MOO_VARS", "S,SR,SRovh,SRinst").split(",")
MA = pd.read_pickle(C/'airway_meta.pkl'); ZA = np.load(C/'airway_Z.npy'); FA = np.load(C/'airway_F.npy'); NA = len(FA)
gid = np.load(C/'airway_gid.npy'); gdur = np.load(C/'airway_gdur.npy')
D2 = json.load(open(DATA/'derived'/'d2_designs.json'))
XF = MA[["Rs", "Rct", "log10Q", "alpha"]].to_numpy(float)
TM = {"S": ("cycle", NC, T0), "SR": ("cycle", NC, T0), "SRovh": ("cycle", 1.0, 1.0), "SRinst": ("group", gid, gdur)}
def baselines(b):
    B = {"Full29": wvec(NA, np.arange(NA))}
    for k in (8, 12, 16, 20, 24):
        B[f"Log{k}"] = wvec(NA, sorted(D2[f"Log{k}"])); B[f"Idx{k}"] = wvec(NA, idx_k(NA, k))
    for k in (12, 16):
        S = np.array(sorted(D2[f"Log{k}"])); B[f"Log{k}w"] = wvec(NA, S, qweights(FA, S))
    for nm in ("Dopt16", "BDopt16", "GA16"): B[nm] = wvec(NA, sorted(D2[f"{nm}|{b}"]))
    out, seen = {}, set()
    for k, w in B.items():
        key = tuple(np.round(w, 6))
        if key not in seen: seen.add(key); out[k] = w
    return out
def eval_sweep(i, ip, inx, w):
    xi = fit_design(FA, ZA[i], w); xp = fit_design(FA, ZA[ip], w); xn = fit_design(FA, ZA[inx], w); xr = ref_from(xp, xn)
    return Lphys(xi, XF[i]), Llog(xi, XF[i]), Lphys(xi, xr), Llog(xi, xr)
t0 = time.time()
for VAR in VARS:
    OUTD = C/f'airway_{VAR}'; OUTD.mkdir(exist_ok=True)
    for b in ("X1", "X2", "X3"):
        fn = OUTD/f"{b}.pkl"
        if fn.exists(): continue
        OLD = pickle.load(open(C/f'airway_moo/{b}.pkl', 'rb')); Rold = OLD["R"]
        tr = MA[MA.qc & (MA.block != b)].sort_values(["unit", "sweep"]); tr = tr[tr.groupby("unit").cumcount() % 20 == 0]
        P = precompute_Z(FA, [ZA[i] for i in tr.index]); P["tmodel"] = TM[VAR]; P["bgroups"] = tr.experiment.astype("category").cat.codes.to_numpy(); P["robust"] = VAR.startswith("SR")
        runs = [run_nsga2(P, s, gen=int(os.environ.get("MOO_GEN", "400"))) for s in (1, 2, 3)]; Wf, Ff = pooled_front(runs)
        B = baselines(b); D = dict(B); kind = {k: "baseline" for k in B}; ref = {}
        for nm, w in B.items():
            if nm.startswith("Full"): continue
            j, fb = pick_rule2(Wf, Ff, P, w)
            if j is not None: D[f"MOO@{nm}"] = Wf[j].astype(float); kind[f"MOO@{nm}"] = "pick"; ref[f"MOO@{nm}"] = nm
        for j in (representatives(Ff, nb=6) if os.environ.get("MOO_REPS", "1") == "1" else []):
            w = Wf[j].astype(float)
            if any(np.allclose(w, v) for v in D.values()): continue
            D[f"front{j}"] = w; kind[f"front{j}"] = "front"
        te = MA[MA.usable & (MA.block == b)].sort_values(["unit", "sweep"]); te = te[te.groupby("unit").cumcount() % 8 == 0]
        new = [nm for nm in D if kind[nm] != "baseline"]
        # reuse earlier refits for any design identical to one already evaluated in the main analysis
        oldw = {nm: np.array([float(v) for v in s.split(",")]) for nm, s in OLD["meta"][["design", "w"]].itertuples(index=False)}
        reuse = {nm: o for nm in new for o, wo in oldw.items() if np.allclose(D[nm], wo)}
        todo = [nm for nm in new if nm not in reuse]
        jobs = [(nm, i) for nm in todo for i in te.index]
        res = Parallel(n_jobs=1)(delayed(eval_sweep)(i, int(te.at[i, "prev_i"]), int(te.at[i, "next_i"]), D[nm]) for nm, i in jobs)
        Rn = pd.DataFrame([dict(block=b, design=nm, i=i, unit=te.at[i, "unit"], dev_phys=r[0], dev_log=r[1], rep_phys=r[2], rep_log=r[3]) for (nm, i), r in zip(jobs, res)])
        Rb = Rold[Rold.design.isin(list(B))].copy()
        Rr = pd.concat([Rold[Rold.design == o].assign(design=nm) for nm, o in reuse.items()]) if reuse else Rold.iloc[:0]
        R = pd.concat([Rb, Rr, Rn], ignore_index=True)
        Pte = precompute_Z(FA, [ZA[i] for i in te.index[::4]]); Pte["tmodel"] = TM[VAR]; Pte["bgroups"] = MA.loc[te.index[::4], "experiment"].astype("category").cat.codes.to_numpy(); Pte["robust"] = P["robust"]
        meta = pd.DataFrame([dict(block=b, design=nm, kind=kind[nm], ref=ref.get(nm, ""), K=int((w > 0).sum()), weighted=bool(not np.allclose(w[w > 0], 1)),
                                  w=",".join(f"{v:g}" for v in w), time=float(p_time(P, w)[0]), **dict(zip(("prec_pred", "bias_pred"), objectives2(P, w)[0][1:])),
                                  **dict(zip(("prec_pred_test", "bias_pred_test"), objectives2(Pte, w)[0][1:]))) for nm, w in D.items()])
        pickle.dump(dict(runs=runs, Wf=Wf, Ff=Ff, R=R, meta=meta, var=VAR), open(fn, "wb"))
        print(VAR, b, "front", len(Ff), "weighted", int((Wf.max(1) > 1).sum()), "picks", sum(k == "pick" for k in kind.values()), "refit", len(todo), "reused", len(reuse), "%.0fs" % (time.time()-t0), flush=True)
