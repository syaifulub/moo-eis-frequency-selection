
import os
from pathlib import Path
exec((Path(__file__).resolve().parents[1]/'src'/'moo_lib.py').read_text())
MA = pd.read_pickle(C/'airway_meta.pkl'); ZA = np.load(C/'airway_Z.npy'); FA = np.load(C/'airway_F.npy'); NA = len(FA)
D2 = json.load(open(DATA/'derived'/'d2_designs.json'))
OUTD = C/'airway_moo'; OUTD.mkdir(exist_ok=True)
XF = MA[["Rs", "Rct", "log10Q", "alpha"]].to_numpy(float)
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
from joblib import Parallel, delayed
t0 = time.time()
for b in ("X1", "X2", "X3"):
    fn = OUTD/f"{b}.pkl"
    if fn.exists(): continue
    tr = MA[MA.qc & (MA.block != b)].sort_values(["unit", "sweep"]); tr = tr[tr.groupby("unit").cumcount() % 20 == 0]
    P = precompute_Z(FA, [ZA[i] for i in tr.index])
    runs = [run_nsga(P, s, pop=200, gen=400) for s in (1, 2, 3)]; Wf, Ff = pooled_front(runs)
    print(b, "train sweeps", len(tr), "front", len(Ff), "weighted", int((Wf.max(1) > 1).sum()), "%.0fs" % (time.time()-t0), flush=True)
    B = baselines(b); D = dict(B); kind = {k: "baseline" for k in B}; ref = {}
    for nm, w in B.items():
        if nm.startswith("Full"): continue
        j, fb = pick_rule(Wf, Ff, P, w)
        if j is not None:
            D[f"MOO@{nm}"] = Wf[j].astype(float); kind[f"MOO@{nm}"] = "pick"; ref[f"MOO@{nm}"] = nm
    for j in representatives(Ff, nb=10):
        w = Wf[j].astype(float)
        if any(np.allclose(w, v) for v in D.values()): continue
        D[f"front{j}"] = w; kind[f"front{j}"] = "front"
    te = MA[MA.usable & (MA.block == b)].sort_values(["unit", "sweep"]); te = te[te.groupby("unit").cumcount() % 8 == 0]
    jobs = [(nm, i) for nm in D for i in te.index]
    res = Parallel(n_jobs=1)(delayed(eval_sweep)(i, int(te.at[i, "prev_i"]), int(te.at[i, "next_i"]), D[nm]) for nm, i in jobs)
    R = pd.DataFrame([dict(block=b, design=nm, i=i, unit=te.at[i, "unit"], dev_phys=r[0], dev_log=r[1], rep_phys=r[2], rep_log=r[3]) for (nm, i), r in zip(jobs, res)])
    Pte = precompute_Z(FA, [ZA[i] for i in te.index[::4]])
    meta = pd.DataFrame([dict(block=b, design=nm, kind=kind[nm], ref=ref.get(nm, ""), K=int((w > 0).sum()), weighted=bool(w.max() > 1 or not np.allclose(w[w > 0], 1)),
                              w=",".join(f"{v:g}" for v in w), time=rel_time_f(FA, w), **dict(zip(("prec_pred", "bias_pred"), objectives(P, w)[0][1:])),
                              **dict(zip(("prec_pred_test", "bias_pred_test"), objectives(Pte, w)[0][1:]))) for nm, w in D.items()])
    pickle.dump(dict(runs=runs, Wf=Wf, Ff=Ff, R=R, meta=meta, n_train=len(tr), n_test=len(te)), open(fn, "wb"))
    print(b, "test sweeps", len(te), "designs", len(D), "%.0fs" % (time.time()-t0), flush=True)
