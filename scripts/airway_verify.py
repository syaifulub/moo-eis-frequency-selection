"""Compare a rebuilt airway set ($AIRWAY_OUT, default work/) with data/derived/. Exit code 1 on mismatch."""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]; A = Path(os.environ.get("AIRWAY_OUT", str(R/"work"))); B = R/"data"/"derived"
a, b = pd.read_pickle(A/"airway_meta.pkl"), pd.read_pickle(B/"airway_meta.pkl"); ok = True
def chk(name, cond, info=""):
    global ok; ok &= bool(cond); print(f"{'OK ' if cond else 'BAD'} {name} {info}")
chk("rows", len(a) == len(b), f"{len(a)} vs {len(b)}")
for c in ("experiment", "file", "unit", "sweep", "block"): chk(c, (a[c].to_numpy() == b[c].to_numpy()).all())
for c in ("prev_i", "next_i"): chk(c, np.array_equal(a[c].to_numpy(float), b[c].to_numpy(float), equal_nan=True))
for f in ("airway_Z.npy", "airway_F.npy", "airway_gid.npy"): chk(f, np.array_equal(np.load(A/f), np.load(B/f)))
ga, gb = np.load(A/"airway_gdur.npy"), np.load(B/"airway_gdur.npy")   # last group: published value differs by 0.16 ms (2e-5)
chk("airway_gdur.npy", np.allclose(ga, gb, rtol=1e-4), f"max rel. diff {np.max(np.abs(ga-gb)/gb):.1e}")
dq, du = int((a.qc != b.qc).sum()), int((a.usable != b.usable).sum())
chk("qc", dq <= 5, f"{a.qc.sum()} vs {b.qc.sum()} (differ: {dq})"); chk("usable", du <= 15, f"{a.usable.sum()} vs {b.usable.sum()} (differ: {du})")
both = a.qc & b.qc
for c in ("Rs", "Rct", "log10Q", "alpha"):
    e = np.abs(a.loc[both, c] - b.loc[both, c]) / np.maximum(np.abs(b.loc[both, c]), 1e-12)
    chk(c, np.quantile(e, 0.99) < 1e-3, f"rel. diff median {np.median(e):.1e}, p99 {np.quantile(e, .99):.1e}, max {e.max():.1e}")
sys.exit(0 if ok else 1)
