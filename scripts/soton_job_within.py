import os
from pathlib import Path
exec((Path(__file__).resolve().parents[1]/'src'/'moo_lib.py').read_text())
# Third data set, within-cell-line split: designs built from four chips are tested on the other four chips of the same cell line.
VARS = os.environ.get("MOO_VARS", "SRw").split(",")
BLK = {"H1-4": ["H1","H2","H3","H4"], "H5-8": ["H5","H6","H7","H8"], "C1-4": ["C1","C2","C3","C4"], "C5-8": ["C5","C6","C7","C8"]}
OTHER = {"H1-4": "H5-8", "H5-8": "H1-4", "C1-4": "C5-8", "C5-8": "C1-4"}
GEN = int(os.environ.get("MOO_GEN", "400"))
MS3 = pd.read_pickle(C/'soton_meta.pkl'); Z3 = np.load(C/'soton_Z.npy'); F3 = np.load(C/'soton_F.npy'); N3 = len(F3)
XF = MS3[["Rs", "Rct", "log10Q", "alpha"]].to_numpy(float)
TM = ("cycle", NC, T0)

def log_indices(Fv, k):
    t = np.geomspace(Fv.min(), Fv.max(), k); idx = []
    for v in t:
        for j in np.argsort(np.abs(np.log(Fv) - np.log(v))):
            if int(j) not in idx: idx.append(int(j)); break
    return np.array(sorted(idx))

def dopt(Fv, Xnom, k, seed, n_random=20, eps_rel=1e-9):
    # local / pseudo-Bayesian D-optimal subset (same construction as the authors' Southampton analysis)
    NFv = len(Fv)
    def info(x0):
        J = jac_model(Fv, x0) / np.abs(model(Fv, x0))[:, None]
        return np.einsum("qi,qj->qij", J.real, J.real) + np.einsum("qi,qj->qij", J.imag, J.imag)
    Ms = np.array([info(x) for x in Xnom]); eps = eps_rel * np.trace(Ms.sum(1), axis1=1, axis2=2) / 4
    crit = lambda S: float(np.mean(np.linalg.slogdet(Ms[:, list(S)].sum(1) + eps[:, None, None] * np.eye(4))[1]))
    def exchange(S):
        S = list(S); best = crit(S); imp = True
        while imp:
            imp = False
            for a in list(S):
                for b in range(NFv):
                    if b in S: continue
                    T = [b if q == a else q for q in S]; c = crit(T)
                    if c > best + 1e-12: S, best, imp = T, c, True; break
                if imp: break
        return tuple(sorted(S)), best
    S = []
    while len(S) < k: S.append(max((q for q in range(NFv) if q not in S), key=lambda q: crit(S + [q])))
    cands = [exchange(S)]; rng = np.random.default_rng(seed)
    for _ in range(n_random): cands.append(exchange(rng.choice(NFv, k, replace=False)))
    return np.array(max(cands, key=lambda t: t[1])[0])

def baselines(b, trq):
    B = {"Full49": wvec(N3, np.arange(N3))}
    for k in (8, 12, 16, 20, 24):
        B[f"Log{k}"] = wvec(N3, log_indices(F3, k)); B[f"Idx{k}"] = wvec(N3, idx_k(N3, k))
    for k in (12, 16):
        S = log_indices(F3, k); B[f"Log{k}w"] = wvec(N3, S, qweights(F3, S))
    Xtr = trq[["Rs", "Rct", "log10Q", "alpha"]].to_numpy()
    sub = Xtr[np.unique(np.round(np.linspace(0, len(Xtr) - 1, 40)).astype(int))]
    j = list(BLK).index(b)
    B["Dopt16"] = wvec(N3, dopt(F3, [np.median(Xtr, axis=0)], 16, seed=j))
    B["BDopt16"] = wvec(N3, dopt(F3, sub, 16, seed=100 + j))
    out, seen = {}, set()
    for k, w in B.items():
        key = tuple(np.round(w, 6))
        if key not in seen: seen.add(key); out[k] = w
    return out

def eval_sweep(i, ip, inx, w):
    xi = fit_design(F3, Z3[i], w); xp = fit_design(F3, Z3[ip], w); xn = fit_design(F3, Z3[inx], w); xr = ref_from(xp, xn)
    return Lphys(xi, XF[i]), Llog(xi, XF[i]), Lphys(xi, xr), Llog(xi, xr)

t0 = time.time()
BASE_R = {}
for VAR in VARS:
    OUTD = C/f'soton_{VAR}'; OUTD.mkdir(exist_ok=True)
    for b in BLK:
        fn = OUTD/f"{b}.pkl"
        if fn.exists(): continue
        trq = MS3[MS3.qc & MS3.unit.isin(BLK[OTHER[b]])]
        tr = trq[trq.groupby("unit").cumcount() % 8 == 0]
        P = precompute_Z(F3, [Z3[i] for i in tr.index]); P["tmodel"] = TM
        P["bgroups"] = tr.unit.astype("category").cat.codes.to_numpy(); P["robust"] = VAR.startswith("SR")
        runs = [run_nsga2(P, s, gen=GEN) for s in (1, 2, 3)]; Wf, Ff = pooled_front(runs)
        print(VAR, b, "train", len(tr), "front", len(Ff), "%.0fs" % (time.time() - t0), flush=True)
        B = baselines(b, trq); D = dict(B); kind = {k: "baseline" for k in B}; ref = {}
        for nm, w in B.items():
            if nm.startswith("Full"): continue
            j, fb = pick_rule2(Wf, Ff, P, w)
            if j is not None: D[f"MOO@{nm}"] = Wf[j].astype(float); kind[f"MOO@{nm}"] = "pick"; ref[f"MOO@{nm}"] = nm
        for j in representatives(Ff, nb=6):
            w = Wf[j].astype(float)
            if any(np.allclose(w, v) for v in D.values()): continue
            D[f"front{j}"] = w; kind[f"front{j}"] = "front"
        te = MS3[MS3.usable & MS3.unit.isin(BLK[b])]; te = te[te.groupby("unit").cumcount() % 8 == 0]
        prev = BASE_R.get(b, {})
        todo = [nm for nm in D if not any(np.allclose(D[nm], wv) for wv in prev.get("w", {}).values())]
        reuse = {nm: o for nm in D if nm not in todo for o, wv in prev["w"].items() if np.allclose(D[nm], wv)}
        jobs = [(nm, i) for nm in todo for i in te.index]
        res = [eval_sweep(i, int(te.at[i, "prev_i"]), int(te.at[i, "next_i"]), D[nm]) for nm, i in jobs]
        Rn = pd.DataFrame([dict(block=b, design=nm, i=i, unit=te.at[i, "unit"], dev_phys=r[0], dev_log=r[1], rep_phys=r[2], rep_log=r[3]) for (nm, i), r in zip(jobs, res)])
        Rr = pd.concat([prev["R"][prev["R"].design == o].assign(design=nm) for nm, o in reuse.items()]) if reuse else Rn.iloc[:0]
        R = pd.concat([Rn, Rr], ignore_index=True)
        BASE_R[b] = dict(R=pd.concat([prev.get("R", R.iloc[:0]), R], ignore_index=True), w={**prev.get("w", {}), **{nm: D[nm] for nm in todo}})
        tes = te.index[::4]
        Pte = precompute_Z(F3, [Z3[i] for i in tes]); Pte["tmodel"] = TM; Pte["bgroups"] = MS3.loc[tes, "unit"].astype("category").cat.codes.to_numpy(); Pte["robust"] = P["robust"]
        meta = pd.DataFrame([dict(block=b, design=nm, kind=kind[nm], ref=ref.get(nm, ""), K=int((w > 0).sum()), weighted=bool(not np.allclose(w[w > 0], 1)),
                                  w=",".join(f"{v:g}" for v in w), time=float(p_time(P, w)[0]), **dict(zip(("prec_pred", "bias_pred"), objectives2(P, w)[0][1:])),
                                  **dict(zip(("prec_pred_test", "bias_pred_test"), objectives2(Pte, w)[0][1:]))) for nm, w in D.items()])
        pickle.dump(dict(runs=runs, Wf=Wf, Ff=Ff, R=R, meta=meta, var=VAR, n_train=len(tr), n_test=len(te)), open(fn, "wb"))
        print(VAR, b, "test", len(te), "designs", len(D), "refit", len(todo), "reused", len(reuse), "%.0fs" % (time.time() - t0), flush=True)
