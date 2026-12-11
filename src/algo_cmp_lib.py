# Optimizer comparison: NSGA-II (main), NSGA-III, SMS-EMOA, MOPSO, MOGWO on the same refit-free three-objective problems.
# Requires moo_lib.py to be exec'd first (FreqProblem2, objectives2, structured_seeds, MixedSampling, LevelMutation,
# EndpointRepair, ArchiveCB, WMAX, KMIN).
# Shared across algorithms: the same initial population (structured seeds + random designs), the same external archive
# of every feasible evaluated design, and the same number of evaluations (pop x iterations).
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.algorithms.moo.sms import SMSEMOA
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.indicators.hv import HV
from pymoo.indicators.igd_plus import IGDPlus

def initial_pop(P, seed, pop=200):
    rng = np.random.default_rng(seed)
    rand = MixedSampling()._do(FreqProblem2(P, WMAX), pop); rand[:, 0] = np.maximum(rand[:, 0], 1); rand[:, -1] = np.maximum(rand[:, -1], 1)
    Sd = structured_seeds(P["f"], WMAX)
    return np.vstack([Sd, rand[:pop-len(Sd)]]) if len(Sd) < pop else Sd[rng.choice(len(Sd), pop, replace=False)]

def repair_int(W, rng):
    """Integer weights 0..WMAX, band ends measured, at least KMIN frequencies (random zero entries set to 1)."""
    W = np.clip(np.round(W), 0, WMAX).astype(int); W[:, 0] = np.maximum(W[:, 0], 1); W[:, -1] = np.maximum(W[:, -1], 1)
    for r in np.where((W > 0).sum(1) < KMIN)[0]:
        z = np.where(W[r] == 0)[0]; W[r, rng.choice(z, KMIN - (W[r] > 0).sum(), replace=False)] = 1
    return W

class Tracker:
    """External archive of every feasible evaluated design plus a trace of the archive's objective vectors."""
    def __init__(self, budget, nrec=20):
        self.cb = ArchiveCB(every=10**9); self.n = 0; self.marks = list(np.linspace(budget/nrec, budget, nrec).astype(int)); self.trace = {}
    def add(self, W, F_):
        self.cb.buf.append((W.astype(int), F_)); self.n += len(W)
        while self.marks and self.n >= self.marks[0]:
            self.cb._flush(); self.trace[self.marks.pop(0)] = self.cb.F.copy()
    def result(self):
        self.cb._flush(); return self.cb.X, self.cb.F

class PymooTrack(Callback):
    def __init__(self, tr): super().__init__(); self.tr = tr
    def notify(self, algorithm):
        pop = algorithm.off if algorithm.off is not None else algorithm.pop
        G = pop.get("G"); feas = (G <= 0).all(1)
        self.tr.add(np.round(pop.get("X")[feas]).astype(int), pop.get("F")[feas])

def run_pymoo(P, seed, name, pop=200, iters=500):
    X0 = initial_pop(P, seed, pop); budget = pop * iters; tr = Tracker(budget)
    kw = dict(sampling=X0, crossover=UniformCrossover(), mutation=LevelMutation(), repair=EndpointRepair(), eliminate_duplicates=True)
    if name == "NSGA-II": alg = NSGA2(pop_size=pop, **kw)
    elif name == "NSGA-III": alg = NSGA3(ref_dirs=get_reference_directions("das-dennis", 3, n_partitions=18), pop_size=pop, **kw)
    elif name == "SMS-EMOA": alg = SMSEMOA(pop_size=pop, n_offsprings=pop, **kw)
    minimize(FreqProblem2(P, WMAX), alg, ("n_evals", budget), seed=seed, verbose=False, callback=PymooTrack(tr))
    return tr

# ---------- adaptive-grid repository shared by MOPSO (Coello Coello et al., 2004) and MOGWO (Mirjalili et al., 2016)
def grid_index(F_, ndiv=7, alpha=0.1):
    lo, hi = F_.min(0), F_.max(0); span = np.where(hi > lo, hi - lo, 1.0); lo = lo - alpha*span; hi = hi + alpha*span
    cell = np.clip(((F_ - lo) / (hi - lo) * ndiv).astype(int), 0, ndiv-1)
    return cell[:, 0] * ndiv*ndiv + cell[:, 1] * ndiv + cell[:, 2]

def nd_merge(RX, RF, X, F_, cap, rng):
    AX = np.vstack([RX, X]) if RX is not None else X; AF = np.vstack([RF, F_]) if RF is not None else F_
    AX, u = np.unique(AX, axis=0, return_index=True); AF = AF[u]
    nd = NonDominatedSorting().do(AF, only_non_dominated_front=True); AX, AF = AX[nd], AF[nd]
    while len(AF) > cap:                       # remove from the most crowded hypercube
        g = grid_index(AF); cells, cnt = np.unique(g, return_counts=True)
        c = rng.choice(cells[cnt == cnt.max()]); k = rng.choice(np.where(g == c)[0]); AX = np.delete(AX, k, 0); AF = np.delete(AF, k, 0)
    return AX, AF

def select_leader(RF, rng, beta=4.0, exclude=()):
    g = grid_index(RF); cells, inv, cnt = np.unique(g, return_inverse=True, return_counts=True)
    p = 1.0 / cnt                                  # roulette: hypercube chosen with probability inversely proportional to its occupancy
    ok = np.ones(len(RF), bool); ok[list(exclude)] = False
    if not ok.any(): ok[:] = True
    w = p[inv] / cnt[inv] * ok; w = w / w.sum()
    return int(rng.choice(len(RF), p=w))

def dominates(a, b): return np.all(a <= b) and np.any(a < b)

def run_mopso(P, seed, pop=200, iters=500, w=0.4, c1=1.0, c2=1.0, rep_cap=200, mut_rate=0.5):
    rng = np.random.default_rng(seed); N = len(P["f"]); tr = Tracker(pop*iters)
    X = initial_pop(P, seed, pop).astype(float); V = np.zeros_like(X); vmax = 0.5*WMAX
    W = repair_int(X, rng); Fv = objectives2(P, W); tr.add(W, Fv)
    PB, PF = X.copy(), Fv.copy(); RX, RF = nd_merge(None, None, X, Fv, rep_cap, rng)
    for it in range(1, iters):
        L = np.array([RX[select_leader(RF, rng)] for _ in range(pop)])
        V = w*V + c1*rng.random(X.shape)*(PB - X) + c2*rng.random(X.shape)*(L - X); V = np.clip(V, -vmax, vmax)
        X = X + V; hit = (X < 0) | (X > WMAX); V[hit] *= -1; X = np.clip(X, 0, WMAX)
        pm = (1 - it/iters) ** (1/mut_rate)               # Coello's decreasing mutation
        for i in np.where(rng.random(pop) < pm)[0]:
            j = rng.integers(N); r = pm*WMAX; X[i, j] = np.clip(X[i, j] + rng.uniform(-r, r), 0, WMAX)
        W = repair_int(X, rng); Fv = objectives2(P, W); tr.add(W, Fv)
        for i in range(pop):
            if dominates(Fv[i], PF[i]) or (not dominates(PF[i], Fv[i]) and rng.random() < 0.5): PB[i], PF[i] = X[i], Fv[i]
        RX, RF = nd_merge(RX, RF, X, Fv, rep_cap, rng)
    return tr

def run_mogwo(P, seed, pop=200, iters=500, rep_cap=200):
    rng = np.random.default_rng(seed); N = len(P["f"]); tr = Tracker(pop*iters)
    X = initial_pop(P, seed, pop).astype(float)
    W = repair_int(X, rng); Fv = objectives2(P, W); tr.add(W, Fv)
    RX, RF = nd_merge(None, None, X, Fv, rep_cap, rng)
    for it in range(1, iters):
        a = 2 - 2*it/iters
        ia = select_leader(RF, rng); ib = select_leader(RF, rng, exclude=(ia,)); idl = select_leader(RF, rng, exclude=(ia, ib))
        Xn = np.zeros_like(X)
        for lead in (RX[ia], RX[ib], RX[idl]):
            A = 2*a*rng.random(X.shape) - a; Cc = 2*rng.random(X.shape)
            Xn += lead - A*np.abs(Cc*lead - X)
        X = np.clip(Xn/3, 0, WMAX)
        W = repair_int(X, rng); Fv = objectives2(P, W); tr.add(W, Fv)
        RX, RF = nd_merge(RX, RF, X, Fv, rep_cap, rng)
    return tr

ALGS = {"NSGA-II": lambda P, s, it: run_pymoo(P, s, "NSGA-II", iters=it), "NSGA-III": lambda P, s, it: run_pymoo(P, s, "NSGA-III", iters=it),
        "SMS-EMOA": lambda P, s, it: run_pymoo(P, s, "SMS-EMOA", iters=it), "MOPSO": lambda P, s, it: run_mopso(P, s, iters=it),
        "MOGWO": lambda P, s, it: run_mogwo(P, s, iters=it)}
