"""Tests for the all-fold optimizer comparison. Requires moo_lib.py (hl, iid_ci, mbb_ci, block_perm_p, holm) to be exec'd.
Unit of analysis: the held-out unit (lung spectrum, airway insert file, chip). For each alternative optimizer a and each unit u,
d_u = mean over reference designs (where both a and NSGA-II have a selection) of [deviation(a's selection) - deviation(NSGA-II's selection)],
the deviation of a unit being the median over its held-out sweeps. Negative d favours the alternative.
Families: lung 28-point grid and grid G (blocked folds B1-B3, whose test spectra partition 60 spectra; moving-block bootstrap and
block sign-flip, block 5), airway (X1-X3, 67 insert files), chip within a cell line (4 blocks, 16 chips), chip across cell lines (both
directions, 16 chips; each direction also reported). Holm adjustment over the 4 alternatives x 5 families."""
AL = ["NSGA-II", "NSGA-III", "SMS-EMOA", "MOPSO", "MOGWO"]
def family(pn):
    if pn.startswith("lung"):
        g, _, fo = pn.partition("_"); fo = fo or "B2"
        return (("lung28" if g == "lung28" else "lungG") + ("" if fo.startswith("B") else "_other"))
    if pn.startswith("airway"): return "airway"
    if pn in ("chip", "chip_Caco2"): return "chip_across"
    return "chip_within"

def unit_diffs(H, fam, alt):
    h = H[H.family == fam]
    U = h.groupby(["problem", "algorithm", "ref", "unit"]).dev.median().reset_index()
    A = U[U.algorithm == alt].set_index(["problem", "ref", "unit"]).dev; N = U[U.algorithm == "NSGA-II"].set_index(["problem", "ref", "unit"]).dev
    j = A.index.intersection(N.index); d = (A.loc[j] - N.loc[j]).groupby(level=["problem", "unit"]).mean()
    return d

def test_family(H, fam, alt, nb=4000, nperm=10000):
    d = unit_diffs(H, fam, alt)
    if fam.startswith("lung"):
        d = d.sort_index(level="unit"); v = d.to_numpy(); ci = mbb_ci(v, block=5, nb=nb); p = block_perm_p(v, block=5, nperm=nperm)
    else:
        v = d.to_numpy(); ci = iid_ci(v, nb=nb); p = block_perm_p(v, block=1, nperm=nperm)
    return dict(family=fam, algorithm=alt, n_units=len(v), hl=hl(v), lo=ci[0], hi=ci[1], p=p, frac_better=float(np.mean(v < 0)))
