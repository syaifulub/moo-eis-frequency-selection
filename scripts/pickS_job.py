"""Main configuration with SMS-EMOA: bias-priority selections from the pooled SMS-EMOA archives (three seeds, algo_cmp runs:
structured seeds, external archive, same number of evaluations as NSGA-II), plus six representative front members, refitted on
the held-out data exactly as in pickB_job.py. Refits of designs identical to ones already evaluated (references, NSGA-II
selections) are reused. Output folders: val_lung_SMS, airway_SMS, soton_SMS (across cell lines), soton_SMSw (within)."""
import os
from pathlib import Path
exec((Path(__file__).resolve().parents[1]/'src'/'moo_lib.py').read_text())
DS = os.environ.get("PICKS_DS", "airway")
ALG = "SMS-EMOA"

def sms_front(pn):
    runs = [pickle.load(open(C/f'algo_cmp/{pn}_{ALG}_{s}.pkl', 'rb')) for s in (1, 2, 3)]
    return pooled_front([(r['X'], r['F']) for r in runs])

def pick_bias(Wf, Ff, P, wref):
    fb = objectives2(P, wref)[0]; ok = (Ff[:, 0] <= fb[0] + 1e-12) & (Ff[:, 1] <= fb[1] + 1e-12)
    if not ok.any(): return None
    return np.where(ok)[0][np.argmin(Ff[ok, 2])]

def meta_rows(P, Pte, D, kind, ref, extra):
    return pd.DataFrame([dict(**extra, design=nm, kind=kind[nm], ref=ref.get(nm, ""), K=int((w > 0).sum()), weighted=bool(not np.allclose(w[w > 0], 1)),
                              w=",".join(f"{v:g}" for v in w), time=float(p_time(P, w)[0]), **dict(zip(("prec_pred", "bias_pred"), objectives2(P, w)[0][1:])),
                              **dict(zip(("prec_pred_test", "bias_pred_test"), objectives2(Pte, w)[0][1:]))) for nm, w in D.items()])

def new_picks(Wf, Ff, P, Mold, nrep=6):
    B = {r.design: np.array([float(v) for v in r.w.split(",")]) for r in Mold[Mold.kind == "baseline"].itertuples()}
    D = dict(B); kind = {k: "baseline" for k in B}; ref = {}
    for nm, w in B.items():
        if nm.startswith("Full"): continue
        j = pick_bias(Wf, Ff, P, w)
        if j is not None: D[f"MOOb@{nm}"] = Wf[j].astype(float); kind[f"MOOb@{nm}"] = "pick"; ref[f"MOOb@{nm}"] = nm
    for j in representatives(Ff, nb=nrep):
        w = Wf[j].astype(float)
        if any(np.allclose(w, v) for v in D.values()): continue
        D[f"front{j}"] = w; kind[f"front{j}"] = "front"
    oldw = {r.design: np.array([float(v) for v in r.w.split(",")]) for r in Mold.itertuples()}
    new = [nm for nm in D if kind[nm] != "baseline"]
    reuse = {nm: o for nm in new for o, wo in oldw.items() if np.allclose(D[nm], wo)}
    return B, D, kind, ref, reuse, [nm for nm in new if nm not in reuse]

t0 = time.time()
if DS in ("airway", "chip_cross", "chip_within"):
    if DS == "airway":
        MM = pd.read_pickle(C/'airway_meta.pkl'); ZZ = np.load(C/'airway_Z.npy'); FF = np.load(C/'airway_F.npy'); src, outd = 'airway_SRb', 'airway_SMS'
        blocks = ("X1", "X2", "X3"); grp = "experiment"; pname = lambda b: "airway" if b == "X2" else f"airway_{b}"
        def split(b):
            tr = MM[MM.qc & (MM.block != b)].sort_values(["unit", "sweep"]); tr = tr[tr.groupby("unit").cumcount() % 20 == 0]
            te = MM[MM.usable & (MM.block == b)].sort_values(["unit", "sweep"]); te = te[te.groupby("unit").cumcount() % 8 == 0]; return tr, te
    else:
        MM = pd.read_pickle(C/'soton_meta.pkl'); ZZ = np.load(C/'soton_Z.npy'); FF = np.load(C/'soton_F.npy'); grp = "unit"
        if DS == "chip_cross":
            src, outd, blocks = 'soton_SRb', 'soton_SMS', ("16HBE", "Caco2"); pname = lambda b: "chip" if b == "16HBE" else "chip_Caco2"
            def split(b):
                trq = MM[MM.qc & (MM.cell != b)]; tr = trq[trq.groupby("unit").cumcount() % 15 == 0]
                te = MM[MM.usable & (MM.cell == b)]; te = te[te.groupby("unit").cumcount() % 8 == 0]; return tr, te
        else:
            BLK = {"H1-4": ["H1", "H2", "H3", "H4"], "H5-8": ["H5", "H6", "H7", "H8"], "C1-4": ["C1", "C2", "C3", "C4"], "C5-8": ["C5", "C6", "C7", "C8"]}
            OTHER = {"H1-4": "H5-8", "H5-8": "H1-4", "C1-4": "C5-8", "C5-8": "C1-4"}
            src, outd, blocks = 'soton_SRwb', 'soton_SMSw', tuple(BLK); pname = lambda b: f"chipw_{b}"
            def split(b):
                trq = MM[MM.qc & MM.unit.isin(BLK[OTHER[b]])]; tr = trq[trq.groupby("unit").cumcount() % 8 == 0]
                te = MM[MM.usable & MM.unit.isin(BLK[b])]; te = te[te.groupby("unit").cumcount() % 8 == 0]; return tr, te
    XF = MM[["Rs", "Rct", "log10Q", "alpha"]].to_numpy(float); TM = ("cycle", NC, T0)
    def eval_sweep(i, ip, inx, w):
        xi = fit_design(FF, ZZ[i], w); xp = fit_design(FF, ZZ[ip], w); xn = fit_design(FF, ZZ[inx], w); xr = ref_from(xp, xn)
        return Lphys(xi, XF[i]), Llog(xi, XF[i]), Lphys(xi, xr), Llog(xi, xr)
    (C/outd).mkdir(exist_ok=True)
    for b in blocks:
        fn = C/outd/f"{b}.pkl"
        if fn.exists(): continue
        OLD = pickle.load(open(C/src/f"{b}.pkl", "rb")); Rold, Mold = OLD["R"], OLD["meta"]
        Wf, Ff = sms_front(pname(b)); tr, te = split(b)
        P = precompute_Z(FF, [ZZ[i] for i in tr.index]); P["tmodel"] = TM; P["bgroups"] = tr[grp].astype("category").cat.codes.to_numpy(); P["robust"] = True
        tes = te.index[::4]; Pte = precompute_Z(FF, [ZZ[i] for i in tes]); Pte["tmodel"] = TM; Pte["bgroups"] = MM.loc[tes, grp].astype("category").cat.codes.to_numpy(); Pte["robust"] = True
        B, D, kind, ref, reuse, todo = new_picks(Wf, Ff, P, Mold)
        jobs = [(nm, i) for nm in todo for i in te.index]
        res = [eval_sweep(i, int(te.at[i, "prev_i"]), int(te.at[i, "next_i"]), D[nm]) for nm, i in jobs]
        Rn = pd.DataFrame([dict(block=b, design=nm, i=i, unit=te.at[i, "unit"], dev_phys=r[0], dev_log=r[1], rep_phys=r[2], rep_log=r[3]) for (nm, i), r in zip(jobs, res)])
        Rr = pd.concat([Rold[Rold.design == o].assign(design=nm) for nm, o in reuse.items()]) if reuse else Rold.iloc[:0]
        R = pd.concat([Rold[Rold.design.isin(list(B))], Rr, Rn], ignore_index=True)
        meta = meta_rows(P, Pte, D, kind, ref, dict(block=b))
        pickle.dump(dict(R=R, meta=meta, Wf=Wf, Ff=Ff), open(fn, "wb"))
        print(DS, b, "front", len(Ff), "picks", sum(k == "pick" for k in kind.values()), "weighted", int(meta[meta.kind == "pick"].weighted.sum()), "refit", len(todo), "reused", len(reuse), "%.0fs" % (time.time() - t0), flush=True)
else:  # lung
    GRIDS = {"grid28": np.arange(NF), "gridG": G_IDX}; (C/'val_lung_SMS').mkdir(exist_ok=True)
    def eval_one(gidx, lab, w, R):
        fg = F[gidx]; z = ZOBS[lab-1][gidx]; xfull = fit(fg, z).x
        xb = fit_design(fg, z, w); zstar = model(fg, xfull); ep, el = [], []
        for rep in range(R):
            zp = perturb(lab, "N1", rep, zstar, stream=11); xh = fit_design(fg, zp, w); ep.append(Lphys(xh, xfull)); el.append(Llog(xh, xfull))
        return Lphys(xb, xfull), Llog(xb, xfull), float(np.median(ep)), float(np.median(el)), bool(at_bound(xb))
    order = [(g, fo) for g in GRIDS for fo in FOLDS]
    if os.environ.get("MOO_REV"): order = order[::-1]
    for gname, fo in order:
        fn = C/'val_lung_SMS'/f"{gname}_{fo}.pkl"; lk = C/'val_lung_SMS'/f"{gname}_{fo}.lock"
        if fn.exists() or lk.exists(): continue
        lk.write_text("x"); gidx = GRIDS[gname]; tr, te = FOLDS[fo]
        pn = ("lung28" if gname == "grid28" else "lungG") + ("" if fo == "B2" else f"_{fo}")
        Wf, Ff = sms_front(pn)
        OLD = pickle.load(open(C/'val_lung_SAb'/f"{gname}_{fo}.pkl", "rb")); Rold, Mold = OLD["R"], OLD["meta"]
        P = precompute_Z(F[gidx], [ZOBS[l-1][gidx] for l in tr]); P["robust"] = False
        Pte = precompute_Z(F[gidx], [ZOBS[l-1][gidx] for l in te]); Pte["robust"] = False
        B, D, kind, ref, reuse, todo = new_picks(Wf, Ff, P, Mold)
        jobs = [(nm, lab) for nm in todo for lab in te]
        res = [eval_one(gidx, lab, D[nm], 50 if kind[nm] == "pick" else 20) for nm, lab in jobs]
        Rn = pd.DataFrame([dict(grid=gname, fold=fo, design=nm, label=lab, bias_phys=r[0], bias_log=r[1], prec_phys=r[2], prec_log=r[3], at_bound=r[4]) for (nm, lab), r in zip(jobs, res)])
        Rr = pd.concat([Rold[Rold.design == o].assign(design=nm) for nm, o in reuse.items()]) if reuse else Rold.iloc[:0]
        R = pd.concat([Rold[Rold.design.isin(list(B))], Rr, Rn], ignore_index=True)
        meta = meta_rows(P, Pte, D, kind, ref, dict(grid=gname, fold=fo))
        pickle.dump(dict(R=R, meta=meta, Wf=Wf, Ff=Ff), open(fn, "wb"))
        print("lung", gname, fo, "front", len(Ff), "picks", sum(k == "pick" for k in kind.values()), "weighted", int(meta[meta.kind == "pick"].weighted.sum()), "refit", len(todo), "reused", len(reuse), "%.0fs" % (time.time() - t0), flush=True)
