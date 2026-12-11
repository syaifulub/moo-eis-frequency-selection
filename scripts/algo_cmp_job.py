import os, sys
from pathlib import Path
exec((Path(__file__).resolve().parents[1]/'src'/'moo_lib.py').read_text())
exec((SRC/'algo_cmp_lib.py').read_text())
from joblib import Parallel, delayed
OUT = C/'algo_cmp'; OUT.mkdir(exist_ok=True)

def problems():
    Ps = {}
    tr = FOLDS["B2"][0]
    for g, gidx in (("lung28", np.arange(NF)), ("lungG", G_IDX)):
        P = precompute_Z(F[gidx], [ZOBS[l-1][gidx] for l in tr]); P["bgroups"] = np.array([SESSION(l) for l in tr]); P["robust"] = False; Ps[g] = (P, 500)
    MA = pd.read_pickle(C/'airway_meta.pkl'); ZA = np.load(C/'airway_Z.npy'); FA = np.load(C/'airway_F.npy')
    t = MA[MA.qc & (MA.block != "X2")].sort_values(["unit", "sweep"]); t = t[t.groupby("unit").cumcount() % 20 == 0]
    P = precompute_Z(FA, [ZA[i] for i in t.index]); P["tmodel"] = ("cycle", NC, T0); P["bgroups"] = t.experiment.astype("category").cat.codes.to_numpy(); P["robust"] = True
    Ps["airway"] = (P, 400)
    MS3 = pd.read_pickle(C/'soton_meta.pkl'); Z3 = np.load(C/'soton_Z.npy'); F3 = np.load(C/'soton_F.npy')
    trq = MS3[MS3.qc & (MS3.cell != "16HBE")]; t = trq[trq.groupby("unit").cumcount() % 15 == 0]
    P = precompute_Z(F3, [Z3[i] for i in t.index]); P["tmodel"] = ("cycle", NC, T0); P["bgroups"] = t.unit.astype("category").cat.codes.to_numpy(); P["robust"] = True
    Ps["chip"] = (P, 400)
    return Ps

PS = problems()
def job(pn, an, seed):
    fn = OUT/f"{pn}_{an}_{seed}.pkl"
    if fn.exists(): return fn.name, "skip"
    P, iters = PS[pn]; t0 = time.time()
    tr = ALGS[an](P, seed, iters); X_, F_ = tr.result()
    pickle.dump(dict(X=X_, F=F_, trace=tr.trace, n_evals=tr.n, secs=time.time()-t0), open(fn, "wb"))
    return fn.name, "%.0fs n=%d evals=%d" % (time.time()-t0, len(F_), tr.n)

jobs = [(pn, an, s) for pn in PS for an in ALGS for s in (1, 2, 3)]
for r in Parallel(n_jobs=2, verbose=0, return_as="generator")(delayed(job)(*j) for j in jobs):
    print(*r, flush=True)
