"""Optimizer comparison on every fold and block: lung (9 folds x 2 grids), airway (X1-X3), chip across (both directions),
chip within (four blocks). Same settings as algo_cmp_job.py; existing results are reused."""
import os, sys
from pathlib import Path
exec((Path(__file__).resolve().parents[1]/'src'/'moo_lib.py').read_text())
exec((SRC/'algo_cmp_lib.py').read_text())
from joblib import Parallel, delayed
OUT = C/'algo_cmp'; OUT.mkdir(exist_ok=True)
MA = pd.read_pickle(C/'airway_meta.pkl'); ZA = np.load(C/'airway_Z.npy'); FA = np.load(C/'airway_F.npy')
MS3 = pd.read_pickle(C/'soton_meta.pkl'); Z3 = np.load(C/'soton_Z.npy'); F3 = np.load(C/'soton_F.npy')
BLK = {"H1-4": ["H1", "H2", "H3", "H4"], "H5-8": ["H5", "H6", "H7", "H8"], "C1-4": ["C1", "C2", "C3", "C4"], "C5-8": ["C5", "C6", "C7", "C8"]}
OTHER = {"H1-4": "H5-8", "H5-8": "H1-4", "C1-4": "C5-8", "C5-8": "C1-4"}

def problem(pn):
    """Training problem and number of iterations; names as in algo_cmp_job.py for the four earlier problems."""
    if pn.startswith("lung"):                       # lung28 / lungG (fold B2) or lung28_F1 etc.
        g, _, fo = pn.partition("_"); fo = fo or "B2"; gidx = np.arange(NF) if g == "lung28" else G_IDX; tr = FOLDS[fo][0]
        P = precompute_Z(F[gidx], [ZOBS[l-1][gidx] for l in tr]); P["bgroups"] = np.array([SESSION(l) for l in tr]); P["robust"] = False
        return P, 500
    if pn.startswith("airway"):                     # airway (X2) / airway_X1 / airway_X3
        b = pn.partition("_")[2] or "X2"
        t = MA[MA.qc & (MA.block != b)].sort_values(["unit", "sweep"]); t = t[t.groupby("unit").cumcount() % 20 == 0]
        P = precompute_Z(FA, [ZA[i] for i in t.index]); P["tmodel"] = ("cycle", NC, T0); P["bgroups"] = t.experiment.astype("category").cat.codes.to_numpy(); P["robust"] = True
        return P, 400
    if pn in ("chip", "chip_Caco2"):                # across cell lines: test cell line 16HBE (chip) or Caco-2
        test = "16HBE" if pn == "chip" else "Caco2"
        trq = MS3[MS3.qc & (MS3.cell != test)]; t = trq[trq.groupby("unit").cumcount() % 15 == 0]
    else:                                           # chipw_H1-4 etc.: within a cell line, built from the other block
        b = pn.partition("_")[2]; trq = MS3[MS3.qc & MS3.unit.isin(BLK[OTHER[b]])]; t = trq[trq.groupby("unit").cumcount() % 8 == 0]
    P = precompute_Z(F3, [Z3[i] for i in t.index]); P["tmodel"] = ("cycle", NC, T0); P["bgroups"] = t.unit.astype("category").cat.codes.to_numpy(); P["robust"] = True
    return P, 400

PROBLEMS = ([f"lung28_{f}" for f in FOLDS if f != "B2"] + [f"lungG_{f}" for f in FOLDS if f != "B2"] + ["airway_X1", "airway_X3", "chip_Caco2"]
            + [f"chipw_{b}" for b in BLK])
def job(pn, an, seed):
    fn = OUT/f"{pn}_{an}_{seed}.pkl"
    if fn.exists(): return fn.name, "skip"
    P, iters = problem(pn); t0 = time.time()
    tr = ALGS[an](P, seed, iters); X_, F_ = tr.result()
    pickle.dump(dict(X=X_, F=F_, trace=tr.trace, n_evals=tr.n, secs=time.time()-t0), open(fn, "wb"))
    return fn.name, "%.0fs n=%d evals=%d" % (time.time()-t0, len(F_), tr.n)

if __name__ == "__main__":
    # airway and chip first (slowest, most important), then lung
    order = [p for p in PROBLEMS if not p.startswith("lung")] + [p for p in PROBLEMS if p.startswith("lung")]
    jobs = [(pn, an, s) for pn in order for an in ALGS for s in (1, 2, 3)]
    for r in Parallel(n_jobs=2, verbose=0, return_as="generator")(delayed(job)(*j) for j in jobs):
        print(*r, flush=True)
