import os, re
from pathlib import Path
exec((Path(__file__).resolve().parents[1]/'src'/'moo_lib.py').read_text())
# Reads the cell-electrode sweeps of the Southampton chip data, fits the full grid, applies quality control.
SD = DATA/'soton'
def read_spec(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            p = ln.rstrip("\n").split("\t")
            if len(p) >= 4 and re.match(r"\d{4}-\d\d-\d\d", p[0]):
                try: rows.append((p[0].strip(), float(p[1]), float(p[2]), float(p[3])))
                except ValueError: pass
    d = pd.DataFrame(rows, columns=["t", "f", "mag", "ph"]); d["sweep"] = (d.f.diff() < 0).cumsum(); return d
rows, ZL, FS = [], [], None
for cl, sub, port, tag in (("16HBE", "hbe/16HBE Data/Growth Data/Electrical Impedance Spectras", 2, "H"), ("Caco2", "caco/Caco-2 Data/Electrical Impedance Spectra", 3, "C")):
    for ch in range(1, 9):
        d = read_spec(SD/sub/f"board0_port{port}_channel{ch}_cellelectrodes.txt")
        for k, g in d.groupby("sweep"):
            if FS is None: FS = g.f.to_numpy(float)
            rows.append(dict(cell=cl, unit=f"{tag}{ch}", sweep=int(k), t=pd.Timestamp(g.t.iloc[0])))
            ZL.append(g.mag.to_numpy() * np.exp(1j * np.deg2rad(g.ph.to_numpy())))
M = pd.DataFrame(rows); Z = np.array(ZL)
M["hours"] = M.groupby("unit").t.transform(lambda s: (s - s.min()).dt.total_seconds() / 3600)
X = np.zeros((len(Z), 4)); nr = np.zeros(len(Z)); st = np.zeros(len(Z), int)
for i, z in enumerate(Z):
    r = fit(FS, z); X[i] = r.x; st[i] = r.status; nr[i] = np.sqrt(np.mean(np.abs(model(FS, r.x) - z) ** 2) / np.mean(np.abs(z) ** 2))
atb = np.any(np.isclose(X, LB, rtol=1e-6) | np.isclose(X, UB, rtol=1e-6) | (X <= LB * (1 + 1e-6) + 1e-12) | (X >= UB * (1 - 1e-6)), axis=1)
M[["Rs", "Rct", "log10Q", "alpha"]] = X; M["nrmse"] = nr; M["at_bound"] = atb; M["qc"] = (st > 0) & (~atb) & (nr <= 0.15)
M["prev_i"] = M.index - 1; M["next_i"] = M.index + 1
pq = M.qc.shift(1, fill_value=False) & (M.unit.shift(1) == M.unit); nq = M.qc.shift(-1, fill_value=False) & (M.unit.shift(-1) == M.unit)
M["usable"] = M.qc & pq & nq
OUTP = Path(os.environ.get("SOTON_OUT", str(C)))
M.to_pickle(OUTP/'soton_meta.pkl'); np.save(OUTP/'soton_Z.npy', Z); np.save(OUTP/'soton_F.npy', FS)
print(M.groupby("cell").agg(sweeps=("qc", "size"), qc=("qc", "sum"), usable=("usable", "sum")))
