"""Hypervolume convergence for lung fold B2 (Fig. 2d-f). Requires moo_lib.py and the pooled fronts written by lung_nsga2_job.py
(fronts_lung/ = random start, no archive; fronts_lung_SA/ = seeded + archive) for the normalisation."""
import os
from pathlib import Path
exec((Path(__file__).resolve().parents[1]/'src'/'moo_lib.py').read_text())
from pymoo.indicators.hv import HV

class TraceCB(ArchiveCB):
    """Stores, every `rec` generations, the archive (main configuration) or the population's non-dominated set."""
    def __init__(self, archive, rec=10):
        super().__init__(every=10**9); self.archive = archive; self.rec = rec; self.trace = {}
    def notify(self, algorithm):
        if self.archive: super().notify(algorithm)
        g = algorithm.n_gen
        if g == 1 or g % self.rec == 0:
            if self.archive:
                self._flush(); self.trace[g] = self.F.copy()
            else:
                pop = algorithm.pop; Fp = pop.get("F"); ok = (pop.get("G") <= 0).all(1); Fp = Fp[ok]
                self.trace[g] = Fp[NonDominatedSorting().do(Fp, only_non_dominated_front=True)].copy()

def run_trace(P, seed, seeded, archive, gen=500):
    rng = np.random.default_rng(seed)
    rand = MixedSampling()._do(FreqProblem2(P, WMAX), 200); rand[:, 0] = np.maximum(rand[:, 0], 1); rand[:, -1] = np.maximum(rand[:, -1], 1); X0 = rand
    if seeded:
        Sd = structured_seeds(P["f"], WMAX); X0 = np.vstack([Sd, rand[:200-len(Sd)]]) if len(Sd) < 200 else Sd[rng.choice(len(Sd), 200, replace=False)]
    alg = NSGA2(pop_size=200, sampling=X0, crossover=UniformCrossover(), mutation=LevelMutation(), repair=EndpointRepair(), eliminate_duplicates=True)
    cb = TraceCB(archive); minimize(FreqProblem2(P, WMAX), alg, ("n_gen", gen), seed=seed, verbose=False, callback=cb)
    return cb.trace

CONF = {"main": (True, True), "seed_noarch": (True, False), "orig": (False, False)}
rows = []
for gname, gidx in {"grid28": np.arange(NF), "gridG": G_IDX}.items():
    tr = FOLDS["B2"][0]; P = precompute_Z(F[gidx], [ZOBS[l-1][gidx] for l in tr]); P["bgroups"] = np.array([SESSION(l) for l in tr]); P["robust"] = False
    A = pickle.load(open(C/f'fronts_lung_SA/{gname}_B2.pkl', 'rb'))['Ff']; O = pickle.load(open(C/f'fronts_lung/{gname}_B2.pkl', 'rb'))['Ff']
    scale = np.array([1.0, max(A[:, 1].max(), O[:, 1].max()), max(A[:, 2].max(), O[:, 2].max())]); hv = HV(ref_point=np.full(3, 1.1))
    for cn, (s, a) in CONF.items():
        for seed in (1, 2, 3):
            for g, Fg in sorted(run_trace(P, seed, s, a).items()):
                rows.append(dict(grid=gname, fold="B2", configuration=cn, seed=seed, generation=g, hypervolume=hv(Fg/scale), n_nondominated=len(Fg)))
pd.DataFrame(rows).to_csv('hv_trace_B2.csv', index=False)
