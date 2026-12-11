
import os, sys
from pathlib import Path
exec((Path(__file__).resolve().parents[1]/'src'/'moo_lib.py').read_text())
VAR = os.environ.get("MOO_VAR", "S")
OUTD = C/f'fronts_lung_{VAR}'; OUTD.mkdir(exist_ok=True)
GRIDS = {"grid28": np.arange(NF), "gridG": G_IDX}; t0 = time.time()
for gname, gidx in GRIDS.items():
    for fo, (tr, te) in FOLDS.items():
        fn = OUTD/f"{gname}_{fo}.pkl"
        if fn.exists(): continue
        P = precompute_Z(F[gidx], [ZOBS[l-1][gidx] for l in tr]); P["bgroups"] = np.array([SESSION(l) for l in tr]); P["robust"] = VAR.startswith("SR")
        runs = [run_nsga2(P, s) for s in (1, 2, 3)]; Wf, Ff = pooled_front(runs)
        pickle.dump(dict(runs=runs, Wf=Wf, Ff=Ff, train=tr, test=te, var=VAR), open(fn, "wb"))
        print(VAR, gname, fo, "front", len(Ff), "weighted", int((Wf.max(1) > 1).sum()), "%.0fs" % (time.time()-t0), flush=True)
