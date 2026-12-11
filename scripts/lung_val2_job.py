
import os
from pathlib import Path
exec((Path(__file__).resolve().parents[1]/'src'/'moo_lib.py').read_text())
from joblib import Parallel, delayed
VAR = os.environ.get("MOO_VAR", "SR"); REPS = VAR.startswith("SR")
GRIDS = {"grid28": np.arange(NF), "gridG": G_IDX}
OUTD = C/f'val_lung_{VAR}'; OUTD.mkdir(exist_ok=True)
def eval_one(gidx, lab, w, R):
    fg = F[gidx]; z = ZOBS[lab-1][gidx]; xfull = fit(fg, z).x
    xb = fit_design(fg, z, w); zstar = model(fg, xfull); ep, el = [], []
    for rep in range(R):
        zp = perturb(lab, "N1", rep, zstar, stream=11); xh = fit_design(fg, zp, w); ep.append(Lphys(xh, xfull)); el.append(Llog(xh, xfull))
    return Lphys(xb, xfull), Llog(xb, xfull), float(np.median(ep)), float(np.median(el)), bool(at_bound(xb))
order = [(g, fo) for g in GRIDS for fo in FOLDS]
if os.environ.get("MOO_REV"): order = order[::-1]
t0 = time.time()
for gname, fo in order:
    gidx = GRIDS[gname]; tr, te = FOLDS[fo]
    fn = OUTD/f"{gname}_{fo}.pkl"; lk = OUTD/f"{gname}_{fo}.lock"
    if fn.exists() or lk.exists(): continue
    ff = C/f'fronts_lung_{VAR}'/f"{gname}_{fo}.pkl"
    while not ff.exists(): time.sleep(20)
    time.sleep(2); lk.write_text("x")
    FR = pickle.load(open(ff, "rb")); Wf, Ff = FR["Wf"], FR["Ff"]
    OLD = pickle.load(open(C/'val_lung'/f"{gname}_{fo}.pkl", "rb")); Rold, Mold = OLD["R"], OLD["meta"]
    P = precompute_Z(F[gidx], [ZOBS[l-1][gidx] for l in tr]); P["bgroups"] = np.array([SESSION(l) for l in tr]); P["robust"] = VAR.startswith("SR")
    Pte = precompute_Z(F[gidx], [ZOBS[l-1][gidx] for l in te]); Pte["bgroups"] = np.array([SESSION(l) for l in te]); Pte["robust"] = P["robust"]
    B = {r.design: np.array([float(v) for v in r.w.split(",")]) for r in Mold[Mold.kind == "baseline"].itertuples()}
    D = dict(B); kind = {k: "baseline" for k in B}; ref = {}
    for nm, w in B.items():
        if nm.startswith("Full"): continue
        j, fb = pick_rule2(Wf, Ff, P, w)
        if j is not None: D[f"MOO@{nm}"] = Wf[j].astype(float); kind[f"MOO@{nm}"] = "pick"; ref[f"MOO@{nm}"] = nm
    if REPS:
        for j in representatives(Ff, nb=6):
            w = Wf[j].astype(float)
            if any(np.allclose(w, v) for v in D.values()): continue
            D[f"front{j}"] = w; kind[f"front{j}"] = "front"
    oldw = {r.design: np.array([float(v) for v in r.w.split(",")]) for r in Mold.itertuples()}
    new = [nm for nm in D if kind[nm] != "baseline"]
    reuse = {nm: o for nm in new for o, wo in oldw.items() if np.allclose(D[nm], wo) and (kind[nm] == "front" or Mold.set_index("design").loc[o, "kind"] != "front")}
    todo = [nm for nm in new if nm not in reuse]
    jobs = [(nm, lab) for nm in todo for lab in te]
    res = Parallel(n_jobs=1)(delayed(eval_one)(gidx, lab, D[nm], 20 if kind[nm] == "front" else 50) for nm, lab in jobs)
    Rn = pd.DataFrame([dict(grid=gname, fold=fo, design=nm, label=lab, bias_phys=r[0], bias_log=r[1], prec_phys=r[2], prec_log=r[3], at_bound=r[4]) for (nm, lab), r in zip(jobs, res)])
    Rb = Rold[Rold.design.isin(list(B))]
    Rr = pd.concat([Rold[Rold.design == o].assign(design=nm) for nm, o in reuse.items()]) if reuse else Rold.iloc[:0]
    R = pd.concat([Rb, Rr, Rn], ignore_index=True)
    meta = pd.DataFrame([dict(grid=gname, fold=fo, design=nm, kind=kind[nm], ref=ref.get(nm, ""), K=int((w > 0).sum()), weighted=bool(not np.allclose(w[w > 0], 1)),
                              w=",".join(f"{v:g}" for v in w), time=float(p_time(P, w)[0]), **dict(zip(("prec_pred", "bias_pred"), objectives2(P, w)[0][1:])),
                              **dict(zip(("prec_pred_test", "bias_pred_test"), objectives2(Pte, w)[0][1:]))) for nm, w in D.items()])
    pickle.dump(dict(R=R, meta=meta), open(fn, "wb"))
    print(VAR, gname, fo, "designs", len(D), "refit", len(todo), "reused", len(reuse), "%.0fs" % (time.time()-t0), flush=True)
