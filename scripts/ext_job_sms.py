import os
from pathlib import Path
exec((Path(__file__).resolve().parents[1]/'src'/'moo_lib.py').read_text())
exec((SRC/'moo_ext.py').read_text())
# SMS-EMOA instead of NSGA-II (main configuration since the optimizer comparison): same operators, seeds, archive and evaluations
from pymoo.algorithms.moo.sms import SMSEMOA
def NSGA2(pop_size, **kw): return SMSEMOA(pop_size=pop_size, n_offsprings=pop_size, **kw)
# SMS-EMOA version of ext_job.py. MODE: DR_chip_cross, DR_chip_within, DR_airway (transfer-aware objective) or GRP_airway (group-structured, instrument time)
MODE = os.environ["EXT_MODE"]; GEN = int(os.environ.get("EXT_GEN", "300"))

def picks(Wf, Ff, Pobj, objfun, Mold):
    B = {r.design: np.array([float(v) for v in r.w.split(",")]) for r in Mold[Mold.kind == "baseline"].itertuples()}
    D = dict(B); kind = {k: "baseline" for k in B}; ref = {}
    for nm, w in B.items():
        if nm.startswith("Full"): continue
        fb = objfun(Pobj, w)[0]
        okp = (Ff[:, 0] <= fb[0]+1e-12) & (Ff[:, 2] <= fb[2]+1e-12)       # precision-priority rule
        if okp.any(): j = np.where(okp)[0][np.argmin(Ff[okp, 1])]; D[f"MOO@{nm}"] = Wf[j].astype(float); kind[f"MOO@{nm}"] = "pick"; ref[f"MOO@{nm}"] = nm
        okb = (Ff[:, 0] <= fb[0]+1e-12) & (Ff[:, 1] <= fb[1]+1e-12)       # bias-priority rule
        if okb.any(): j = np.where(okb)[0][np.argmin(Ff[okb, 2])]; D[f"MOOb@{nm}"] = Wf[j].astype(float); kind[f"MOOb@{nm}"] = "pickb"; ref[f"MOOb@{nm}"] = nm
    return B, D, kind, ref

if MODE.endswith("airway"):
    MM = pd.read_pickle(C/'airway_meta.pkl'); ZZ = np.load(C/'airway_Z.npy'); FF = np.load(C/'airway_F.npy'); grp = "experiment"; blocks = ("X1", "X2", "X3")
    gid = np.load(C/'airway_gid.npy'); gdur = np.load(C/'airway_gdur.npy')
    src = 'airway_SRinst' if MODE.startswith("GRP") else 'airway_SR'
    def split(b):
        tr = MM[MM.qc & (MM.block != b)].sort_values(["unit", "sweep"]); tr = tr[tr.groupby("unit").cumcount() % 20 == 0]
        te = MM[MM.usable & (MM.block == b)].sort_values(["unit", "sweep"]); te = te[te.groupby("unit").cumcount() % 8 == 0]; return tr, te
else:
    MM = pd.read_pickle(C/'soton_meta.pkl'); ZZ = np.load(C/'soton_Z.npy'); FF = np.load(C/'soton_F.npy'); grp = "unit"
    if MODE == "DR_chip_cross":
        src, blocks = 'soton_SR', ("16HBE", "Caco2")
        def split(b):
            trq = MM[MM.qc & (MM.cell != b)]; tr = trq[trq.groupby("unit").cumcount() % 15 == 0]
            te = MM[MM.usable & (MM.cell == b)]; te = te[te.groupby("unit").cumcount() % 8 == 0]; return tr, te
    else:
        BLK = {"H1-4": ["H1", "H2", "H3", "H4"], "H5-8": ["H5", "H6", "H7", "H8"], "C1-4": ["C1", "C2", "C3", "C4"], "C5-8": ["C5", "C6", "C7", "C8"]}
        OTHER = {"H1-4": "H5-8", "H5-8": "H1-4", "C1-4": "C5-8", "C5-8": "C1-4"}; src, blocks = 'soton_SRw', tuple(BLK)
        def split(b):
            trq = MM[MM.qc & MM.unit.isin(BLK[OTHER[b]])]; tr = trq[trq.groupby("unit").cumcount() % 8 == 0]
            te = MM[MM.usable & MM.unit.isin(BLK[b])]; te = te[te.groupby("unit").cumcount() % 8 == 0]; return tr, te
XF = MM[["Rs", "Rct", "log10Q", "alpha"]].to_numpy(float)
def eval_sweep(i, ip, inx, w):
    xi = fit_design(FF, ZZ[i], w); xp = fit_design(FF, ZZ[ip], w); xn = fit_design(FF, ZZ[inx], w); xr = ref_from(xp, xn)
    return Lphys(xi, XF[i]), Llog(xi, XF[i]), Lphys(xi, xr), Llog(xi, xr)

outd = C/f"ext_{MODE}_SMS"; outd.mkdir(exist_ok=True); t0 = time.time()
for b in blocks:
    fn = outd/f"{b}.pkl"
    if fn.exists(): continue
    OLD = pickle.load(open(C/src/f"{b}.pkl", "rb")); Rold, Mold = OLD["R"], OLD["meta"]
    tr, te = split(b)
    if MODE.startswith("DR"):
        P = precompute_ZJ(FF, [ZZ[i] for i in tr.index]); P["tmodel"] = ("cycle", NC, T0); P["bgroups"] = tr[grp].astype("category").cat.codes.to_numpy(); P["robust"] = True
        eps, per, kdim = lopo_radius(P); P["eps"] = eps
        runs = [run_nsga_dr(P, s, gen=GEN) for s in (1, 2, 3)]; objf = objectives_dr; info = dict(eps=eps, eps_per=per, kdim=kdim)
    else:
        P = precompute_Z(FF, [ZZ[i] for i in tr.index]); P["tmodel"] = ("group", gid, gdur); P["bgroups"] = tr[grp].astype("category").cat.codes.to_numpy(); P["robust"] = True
        runs = [run_group_nsga(P, gid, s, gen=GEN) for s in (1, 2, 3)]; objf = objectives2; info = {}
    Wf, Ff = pooled_front(runs)
    B, D, kind, ref = picks(Wf, Ff, P, objf, Mold)
    oldw = {r.design: np.array([float(v) for v in r.w.split(",")]) for r in Mold.itertuples()}
    new = [nm for nm in D if kind[nm] != "baseline"]
    reuse = {nm: o for nm in new for o, wo in oldw.items() if np.allclose(D[nm], wo)}
    todo = [nm for nm in new if nm not in reuse]
    jobs = [(nm, i) for nm in todo for i in te.index]
    res = [eval_sweep(i, int(te.at[i, "prev_i"]), int(te.at[i, "next_i"]), D[nm]) for nm, i in jobs]
    Rn = pd.DataFrame([dict(block=b, design=nm, i=i, unit=te.at[i, "unit"], dev_phys=r[0], dev_log=r[1], rep_phys=r[2], rep_log=r[3]) for (nm, i), r in zip(jobs, res)])
    Rr = pd.concat([Rold[Rold.design == o].assign(design=nm) for nm, o in reuse.items()]) if reuse else Rold.iloc[:0]
    R = pd.concat([Rold[Rold.design.isin(list(B))], Rr, Rn], ignore_index=True)
    meta = pd.DataFrame([dict(block=b, design=nm, kind=kind[nm], ref=ref.get(nm, ""), K=int((w > 0).sum()), weighted=bool(not np.allclose(w[w > 0], 1)),
                              w=",".join(f"{v:g}" for v in w), time=float(p_time(P, w)[0]), **dict(zip(("prec_pred", "bias_pred"), objf(P, w)[0][1:]))) for nm, w in D.items()])
    pickle.dump(dict(Wf=Wf, Ff=Ff, R=R, meta=meta, info=info), open(fn, "wb"))
    print(MODE, b, "front", len(Ff), "weighted", int((Wf.max(1) > 1).sum()), "designs", len(D), "refit", len(todo), "reused", len(reuse), info.get("eps", ""), "%.0fs" % (time.time()-t0), flush=True)
