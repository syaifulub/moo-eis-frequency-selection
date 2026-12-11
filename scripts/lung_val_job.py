
import os
from pathlib import Path
exec((Path(__file__).resolve().parents[1]/'src'/'moo_lib.py').read_text())
from joblib import Parallel, delayed
DD = pd.read_csv(DATA/'derived'/'designs_and_folds.csv')
GRIDS = {"grid28": np.arange(NF), "gridG": G_IDX}
OUTD = C/'val_lung'; OUTD.mkdir(exist_ok=True)
def baselines(gname, fo):
    gidx = GRIDS[gname]; fg = F[gidx]; N = len(fg); B = {f"Full{N}": wvec(N, np.arange(N))}
    for k in (8, 12, 16, 20, 24):
        if k < N: B[f"Log{k}"] = wvec(N, log_k_on(fg, k)); B[f"Idx{k}"] = wvec(N, idx_k(N, k))
    if gname == "grid28":
        for r in DD[DD.design.isin(["Dopt16", "BDopt16", "GA16"]) & (DD.fold == fo)].itertuples():
            B[r.design] = wvec(N, sorted(int(v) for v in r.idx.split(",")))
    else:
        for k in (12, 16):
            S = log_k_on(fg, k); B[f"Log{k}w"] = wvec(N, S, qweights(fg, S))
    out, seen = {}, set()
    for k, w in B.items():
        key = tuple(np.round(w, 6))
        if key not in seen: seen.add(key); out[k] = w
    return out
def eval_one(gidx, lab, w, R):
    fg = F[gidx]; z = ZOBS[lab-1][gidx]; xfull = fit(fg, z).x
    xb = fit_design(fg, z, w); zstar = model(fg, xfull); ep, el = [], []
    for rep in range(R):
        zp = perturb(lab, "N1", rep, zstar, stream=11); xh = fit_design(fg, zp, w); ep.append(Lphys(xh, xfull)); el.append(Llog(xh, xfull))
    return Lphys(xb, xfull), Llog(xb, xfull), float(np.median(ep)), float(np.median(el)), bool(at_bound(xb))
t0 = time.time()
for gname, gidx in GRIDS.items():
    for fo, (tr, te) in FOLDS.items():
        fn = OUTD/f"{gname}_{fo}.pkl"
        if fn.exists(): continue
        ff = C/'fronts_lung'/f"{gname}_{fo}.pkl"
        while not ff.exists(): time.sleep(20)
        time.sleep(2); FR = pickle.load(open(ff, "rb")); Wf, Ff = FR["Wf"], FR["Ff"]
        P = precompute_Z(F[gidx], [ZOBS[l-1][gidx] for l in tr]); Pte = precompute_Z(F[gidx], [ZOBS[l-1][gidx] for l in te])
        B = baselines(gname, fo); D = dict(B); kind = {k: "baseline" for k in B}; ref = {}
        for nm, w in B.items():
            if nm.startswith("Full"): continue
            j, fb = pick_rule(Wf, Ff, P, w)
            if j is not None: D[f"MOO@{nm}"] = Wf[j].astype(float); kind[f"MOO@{nm}"] = "pick"; ref[f"MOO@{nm}"] = nm
        for j in representatives(Ff, nb=10):
            w = Wf[j].astype(float)
            if any(np.allclose(w, v) for v in D.values()): continue
            D[f"front{j}"] = w; kind[f"front{j}"] = "front"
        jobs = [(nm, lab) for nm in D for lab in te]
        res = Parallel(n_jobs=1)(delayed(eval_one)(gidx, lab, D[nm], 20 if kind[nm] == "front" else 50) for nm, lab in jobs)
        R = pd.DataFrame([dict(grid=gname, fold=fo, design=nm, label=lab, bias_phys=r[0], bias_log=r[1], prec_phys=r[2], prec_log=r[3], at_bound=r[4]) for (nm, lab), r in zip(jobs, res)])
        meta = pd.DataFrame([dict(grid=gname, fold=fo, design=nm, kind=kind[nm], ref=ref.get(nm, ""), K=int((w > 0).sum()),
                                  weighted=bool(not np.allclose(w[w > 0], 1)), w=",".join(f"{v:g}" for v in w), time=rel_time_f(F[gidx], w),
                                  **dict(zip(("prec_pred", "bias_pred"), objectives(P, w)[0][1:])), **dict(zip(("prec_pred_test", "bias_pred_test"), objectives(Pte, w)[0][1:])))
                             for nm, w in D.items()])
        pickle.dump(dict(R=R, meta=meta), open(fn, "wb"))
        print(gname, fo, "designs", len(D), "test", len(te), "%.0fs" % (time.time()-t0), flush=True)
