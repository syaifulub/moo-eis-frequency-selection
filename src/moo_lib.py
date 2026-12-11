
import os, json, time, re, pickle, warnings
import numpy as np, pandas as pd
from pathlib import Path
from scipy.optimize import least_squares
warnings.filterwarnings("ignore", category=RuntimeWarning)
# Repository layout: src/ (libraries), scripts/ (jobs), data/ (inputs), work/ (intermediate results; MOO_WORK overrides).
# Scripts exec this file, so __file__ is the calling script in scripts/; MOO_ROOT overrides the repository root.
import shutil
ROOT = Path(os.environ.get("MOO_ROOT", Path(__file__).resolve().parents[1])); SRC = ROOT/'src'; DATA = ROOT/'data'
C = Path(os.environ.get("MOO_WORK", ROOT/'work')); C.mkdir(parents=True, exist_ok=True)
for _p in (DATA/'derived').glob('*'):          # derived airway and chip arrays are read from work/
    if _p.suffix in ('.npy', '.pkl') and not (C/_p.name).exists(): shutil.copy(_p, C/_p.name)
_SRC = (SRC/'eis_notebook_src.py').read_text().splitlines()
def _run(a, b): exec("\n".join(_SRC[a-1:b]), globals())
MODE = "full"; OUT_DIR = str(C/'eis_results_tmp'); N_JOBS = -1
_run(33, 55); _run(90, 103); _run(125, 167); _run(289, 302); _run(336, 344)
LABELS, F, ZOBS, AUDIT = load_workbook(str(DATA/'EISdata.xlsx')); NF = len(F)
G_IDX = np.array([0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 24, 27])
SIG = 0.03; NC, T0 = 10.0, 0.05; KMIN = 6; WMAX = 5

def rel_time_f(f, w):
    t = NC/f+T0; s = (np.asarray(w) > 0).astype(float); return (t*s).sum(-1)/t.sum()

def precompute_Z(f, Zs):
    """Zs: list of complex spectra on grid f. Returns per-spectrum info contributions A, residual gradients g, full fits X."""
    A, g, X = [], [], []
    for z in Zs:
        x = fit(f, z).x; w = 1/np.abs(z); rho = (model(f, x)-z)*w; J = jac_model(f, x)*w[:, None]
        A.append(np.einsum("fi,fj->fij", J.real, J.real)+np.einsum("fi,fj->fij", J.imag, J.imag))
        g.append(J.real*rho.real[:, None]+J.imag*rho.imag[:, None]); X.append(x)
    return dict(f=np.asarray(f), A=np.array(A), g=np.array(g), X=np.array(X))

def ceff_v(X): return (10.0**X[..., 2])**(1/X[..., 3])*X[..., 1]**((1-X[..., 3])/X[..., 3])
def grad_logphys(X):
    Rs, Rct, q, a = X.T; Gm = np.zeros((len(X), 4, 4))
    Gm[:, 0, 0] = 1/Rs; Gm[:, 1, 1] = 1/Rct; Gm[:, 2, 3] = 1/a
    Gm[:, 3, 1] = (1-a)/(a*Rct); Gm[:, 3, 2] = np.log(10)/a; Gm[:, 3, 3] = -(q*np.log(10))/a**2-np.log(Rct)/a**2
    return Gm

def objectives(P, W, agg=np.median):
    """W [n,N] non-negative frequency weights (0 = not measured). f1 relative sweep time, f2 predicted precision error (sandwich covariance,
    proportional noise SIG, expected |log error| averaged over Rs,Rct,alpha,Ceff), f3 first-order (Eq. 10) bias from the full-grid estimate (L_phys)."""
    W = np.atleast_2d(W).astype(float)
    H = np.einsum("nf,tfij->ntij", W, P["A"]); M = np.einsum("nf,tfij->ntij", W**2, P["A"]); b = np.einsum("nf,tfi->nti", W, P["g"])
    H = H+1e-12*np.trace(P["A"].sum(1), axis1=1, axis2=2)[None, :, None, None]*np.eye(4)
    Hi = np.linalg.inv(H); dx = -np.einsum("ntij,ntj->nti", Hi, b)
    X = P["X"][None]; Xn = X+dx; ok = (Xn[..., 0] > 0) & (Xn[..., 1] > 0) & (Xn[..., 3] > 0)
    Xs = np.where(ok[..., None], Xn, X)
    lp = lambda Y: np.stack([np.log(Y[..., 0]), np.log(Y[..., 1]), np.log(Y[..., 3]), np.log(ceff_v(Y))], -1)
    bias = np.where(ok, np.abs(lp(Xs)-lp(np.broadcast_to(X, Xn.shape))).mean(-1), 1.0)
    cov = (SIG**2/2)*np.einsum("ntij,ntjk,ntkl->ntil", Hi, M, Hi)
    Gm = np.broadcast_to(grad_logphys(P["X"])[None], cov.shape)
    vy = np.einsum("ntij,ntjk,ntik->nti", Gm, cov, Gm)
    sd = np.sqrt(np.clip(vy, 0, None)).mean(-1)*np.sqrt(2/np.pi)
    return np.c_[rel_time_f(P["f"], W), agg(sd, axis=1), agg(bias, axis=1)]

# ---------------- NSGA-II, mixed variables: integer level 0..WMAX per frequency
from pymoo.core.problem import Problem
from pymoo.core.sampling import Sampling
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.ux import UniformCrossover
from pymoo.core.mutation import Mutation
from pymoo.optimize import minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

class FreqProblem(Problem):
    def __init__(self, P, wmax):
        self.P = P; super().__init__(n_var=len(P["f"]), n_obj=3, n_ieq_constr=1, xl=0, xu=wmax, vtype=int)
    def _evaluate(self, X, out, *a, **k):
        W = np.round(X).astype(float); n = (W > 0).sum(1); Fv = np.full((len(W), 3), 10.0); ok = n >= 4
        if ok.any(): Fv[ok] = objectives(self.P, W[ok])
        out["F"] = Fv; out["G"] = (KMIN-n)[:, None]

class MixedSampling(Sampling):
    def _do(self, problem, n, **kw):
        rng = np.random.default_rng(); N = problem.n_var; wmax = int(problem.xu[0]); X = np.zeros((n, N), int)
        for i in range(n):
            s = rng.random(N) < rng.uniform(0.2, 1.0); X[i, s] = 1
            if wmax > 1 and i % 2 == 1:   # half of the start population carries random non-uniform weights
                hw = s & (rng.random(N) < 0.4); X[i, hw] = rng.integers(2, wmax+1, hw.sum())
        return X

class LevelMutation(Mutation):
    """Per variable with prob ~1.5/N: toggle measured/not measured (new level 1), or, if wmax>1, step the weight by +-1 (kept >= 1)."""
    def _do(self, problem, X, **kw):
        rng = np.random.default_rng(); X = np.round(X).astype(int).copy(); N = X.shape[1]; wmax = int(problem.xu[0]); p = 1.5/N
        for i in range(len(X)):
            for j in np.where(rng.random(N) < p)[0]:
                if wmax == 1 or rng.random() < 0.5: X[i, j] = 0 if X[i, j] > 0 else 1
                elif X[i, j] > 0: X[i, j] = int(np.clip(X[i, j]+rng.choice([-1, 1]), 1, wmax))
        return X

from pymoo.core.repair import Repair
ENDPOINTS = True   # main analysis: lowest and highest grid frequency always measured (band kept; designs thin inside it)
class EndpointRepair(Repair):
    def _do(self, problem, X, **kw):
        X = np.round(X).astype(int)
        if ENDPOINTS: X[:, 0] = np.maximum(X[:, 0], 1); X[:, -1] = np.maximum(X[:, -1], 1)
        return X
def run_nsga(P, seed, wmax=WMAX, pop=200, gen=500):
    alg = NSGA2(pop_size=pop, sampling=MixedSampling(), crossover=UniformCrossover(), mutation=LevelMutation(), repair=EndpointRepair(), eliminate_duplicates=True)
    r = minimize(FreqProblem(P, wmax), alg, ("n_gen", gen), seed=seed, verbose=False)
    return np.round(r.X).astype(int), r.F

def pooled_front(runs):
    Xs = np.vstack([r[0] for r in runs]); Fs = np.vstack([r[1] for r in runs])
    Xs, u = np.unique(Xs, axis=0, return_index=True); Fs = Fs[u]
    nd = NonDominatedSorting().do(Fs, only_non_dominated_front=True); return Xs[nd], Fs[nd]

# ---------------- designs
def idx_k(N, k): return np.unique(np.round(np.linspace(0, N-1, k)).astype(int))
def log_k_on(f, k):
    t = np.geomspace(f.min(), f.max(), k); idx = []
    for v in t:
        for j in np.argsort(np.abs(np.log(f)-np.log(v))):
            if int(j) not in idx: idx.append(int(j)); break
    return np.array(sorted(idx))
def qweights(fg, S):
    return np.bincount(np.argmin(np.abs(np.log(fg[:, None])-np.log(fg[S][None, :])), axis=1), minlength=len(S)).astype(float)
def wvec(N, S, q=None):
    w = np.zeros(N); w[np.asarray(S)] = 1.0 if q is None else q; return w

def pick_rule(Wf, Ff, P, wref):
    """Pre-declared: among front members with time <= reference time and predicted bias <= reference predicted bias, minimise predicted precision."""
    fb = objectives(P, wref)[0]; ok = (Ff[:, 0] <= fb[0]+1e-12) & (Ff[:, 2] <= fb[2]+1e-12)
    if not ok.any(): return None, fb
    j = np.where(ok)[0][np.argmin(Ff[ok, 1])]; return j, fb

def representatives(Ff, nb=10):
    bins = np.linspace(Ff[:, 0].min(), Ff[:, 0].max()+1e-9, nb+1); sel = set()
    for a, b in zip(bins[:-1], bins[1:]):
        w = np.where((Ff[:, 0] >= a) & (Ff[:, 0] < b))[0]
        if len(w): sel.add(int(w[np.argmin(Ff[w, 1])])); sel.add(int(w[np.argmin(Ff[w, 2])]))
    return sorted(sel)

# ---------------- fitting with weights and error metric
def fitw(f, z, q=None):
    if q is None or np.allclose(q, 1): return fit(f, z).x
    wg = np.sqrt(q)/np.abs(z)
    fun = lambda x: (lambda r: np.r_[r.real, r.imag])((model(f, x)-z)*wg)
    jac = lambda x: (lambda J: np.vstack([J.real, J.imag]))(jac_model(f, x)*wg[:, None])
    base = init_point(z); best = None
    for st in STARTS:
        x0 = base.copy()
        if st is not None: x0[2], x0[3] = st
        r = least_squares(fun, np.clip(x0, LB+1e-6, UB-1e-6), jac=jac, bounds=(LB, UB), method="trf", **TOL)
        if best is None or r.cost < best.cost: best = r
    return best.x
def fit_design(f, z, w):
    S = np.where(w > 0)[0]; return fitw(f[S], z[S], w[S])
def Lphys(x, xr):
    a = np.abs(np.log(np.array([x[0], x[1], x[3]])/np.array([xr[0], xr[1], xr[3]])))
    return float(np.r_[a, abs(np.log(ceff(x)/ceff(xr)))].mean())
def Llog(x, xr): return float(np.abs(np.log(phys(x)/phys(xr))).mean())
def ref_from(xa, xb): return np.array([np.sqrt(xa[0]*xb[0]), np.sqrt(xa[1]*xb[1]), (xa[2]+xb[2])/2, (xa[3]+xb[3])/2])

# ---------------- statistics (as in the manuscript: HL, moving-block bootstrap, block sign-flip permutation, Holm)
def hl(d):
    d = np.asarray(d, float); w = (d[:, None]+d[None, :])/2; return float(np.median(w[np.triu_indices(len(d))]))
def mbb_ci(d, block=5, nb=2000, seed=0):
    rng = np.random.default_rng(seed); d = np.asarray(d, float); n = len(d); bl = min(block, n); st = np.arange(n-bl+1); est = []
    for _ in range(nb):
        s = rng.choice(st, int(np.ceil(n/bl))); ii = np.concatenate([np.arange(a, a+bl) for a in s])[:n]; est.append(hl(d[ii]))
    return np.percentile(est, [2.5, 97.5])
def block_perm_p(d, block=5, nperm=5000, seed=1):
    rng = np.random.default_rng(seed); d = np.asarray(d, float); n = len(d); nb = int(np.ceil(n/block)); obs = abs(hl(d)); cnt = 0
    for _ in range(nperm):
        s = np.repeat(rng.choice([-1, 1], nb), block)[:n]; cnt += abs(hl(d*s)) >= obs-1e-15
    return (cnt+1)/(nperm+1)
def iid_ci(d, nb=2000, seed=0):
    rng = np.random.default_rng(seed); d = np.asarray(d, float); n = len(d)
    return np.percentile([hl(d[rng.integers(0, n, n)]) for _ in range(nb)], [2.5, 97.5])
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m-r)*p[i]); adj[i] = min(1, run)
    return adj

# ---------------- v2 additions: time models, robust bias aggregation, structured seeding
def p_time(P, W):
    W = np.atleast_2d(W); on = (W > 0).astype(float); tm = P.get("tmodel", ("cycle", NC, T0))
    if tm[0] == "cycle":
        t = tm[1]/P["f"]+tm[2]; return (on*t).sum(-1)/t.sum()
    gid, gdur = tm[1], tm[2]                       # instrument groups: a group costs its duration if any member is measured
    G = np.stack([on[:, gid == g].max(1) for g in range(len(gdur))], 1)
    return (G*gdur).sum(-1)/gdur.sum()

def per_spec(P, W):
    """per-spectrum predicted precision error and bias, arrays [n, T]"""
    W = np.atleast_2d(W).astype(float)
    H = np.einsum("nf,tfij->ntij", W, P["A"]); M = np.einsum("nf,tfij->ntij", W**2, P["A"]); b = np.einsum("nf,tfi->nti", W, P["g"])
    H = H+1e-12*np.trace(P["A"].sum(1), axis1=1, axis2=2)[None, :, None, None]*np.eye(4)
    Hi = np.linalg.inv(H); dx = -np.einsum("ntij,ntj->nti", Hi, b)
    X = P["X"][None]; Xn = X+dx; ok = (Xn[..., 0] > 0) & (Xn[..., 1] > 0) & (Xn[..., 3] > 0)
    Xs = np.where(ok[..., None], Xn, X)
    lp = lambda Y: np.stack([np.log(Y[..., 0]), np.log(Y[..., 1]), np.log(Y[..., 3]), np.log(ceff_v(Y))], -1)
    bias = np.where(ok, np.abs(lp(Xs)-lp(np.broadcast_to(X, Xn.shape))).mean(-1), 1.0)
    cov = (SIG**2/2)*np.einsum("ntij,ntjk,ntkl->ntil", Hi, M, Hi)
    Gm = np.broadcast_to(grad_logphys(P["X"])[None], cov.shape)
    sd = np.sqrt(np.clip(np.einsum("ntij,ntjk,ntik->nti", Gm, cov, Gm), 0, None)).mean(-1)*np.sqrt(2/np.pi)
    return sd, bias

def objectives2(P, W):
    """f1 time (P's time model); f2 median predicted precision; f3 bias: median over spectra, or, if P['robust'],
    the worst (largest) of the per-group medians over P['bgroups'] (experiments or recording sessions)."""
    sd, bias = per_spec(P, W)
    if P.get("robust", False):
        grp = P["bgroups"]; f3 = np.max(np.stack([np.median(bias[:, grp == g], axis=1) for g in np.unique(grp)], 1), 1)
    else: f3 = np.median(bias, axis=1)
    return np.c_[p_time(P, W), np.median(sd, axis=1), f3]

class FreqProblem2(Problem):
    def __init__(self, P, wmax):
        self.P = P; super().__init__(n_var=len(P["f"]), n_obj=3, n_ieq_constr=1, xl=0, xu=wmax, vtype=int)
    def _evaluate(self, X, out, *a, **k):
        W = np.round(X).astype(float); n = (W > 0).sum(1); Fv = np.full((len(W), 3), 10.0); ok = n >= 4
        if ok.any(): Fv[ok] = objectives2(self.P, W[ok])
        out["F"] = Fv; out["G"] = (KMIN-n)[:, None]

def structured_seeds(f, wmax=WMAX):
    """Uniform-by-index, logarithmic and density-weighted logarithmic designs for every K >= KMIN, band ends kept, weights clipped to wmax."""
    N = len(f); S = []
    for k in range(KMIN, N+1):
        for idx in (idx_k(N, k), log_k_on(f, k)):
            w = wvec(N, idx); w[0] = max(w[0], 1); w[-1] = max(w[-1], 1); S.append(w)
        Sk = log_k_on(f, k); q = np.clip(np.round(qweights(f, Sk)), 1, wmax); S.append(wvec(N, Sk, q))
    S = np.unique(np.array(S).astype(int), axis=0); return S

def run_nsga2(P, seed, wmax=WMAX, pop=200, gen=500, seeded=True):
    rng = np.random.default_rng(seed); N = len(P["f"])
    rand = MixedSampling()._do(FreqProblem2(P, wmax), pop)
    rand[:, 0] = np.maximum(rand[:, 0], 1); rand[:, -1] = np.maximum(rand[:, -1], 1)
    X0 = rand
    if seeded:
        Sd = structured_seeds(P["f"], wmax); X0 = np.vstack([Sd, rand[:pop-len(Sd)]]) if len(Sd) < pop else Sd[rng.choice(len(Sd), pop, replace=False)]
    alg = NSGA2(pop_size=pop, sampling=X0, crossover=UniformCrossover(), mutation=LevelMutation(), repair=EndpointRepair(), eliminate_duplicates=True)
    r = minimize(FreqProblem2(P, wmax), alg, ("n_gen", gen), seed=seed, verbose=False)
    return np.round(r.X).astype(int), r.F

def pick_rule2(Wf, Ff, P, wref):
    fb = objectives2(P, wref)[0]; ok = (Ff[:, 0] <= fb[0]+1e-12) & (Ff[:, 2] <= fb[2]+1e-12)
    if not ok.any(): return None, fb
    j = np.where(ok)[0][np.argmin(Ff[ok, 1])]; return j, fb

SESSION = lambda lab: 0 if lab <= 50 else (1 if lab <= 68 else 2)    # lung recording sessions (session folds P1-P3)

# ---------------- v2b: external archive of every non-dominated design evaluated (avoids loss by crowding truncation)
from pymoo.core.callback import Callback
class ArchiveCB(Callback):
    def __init__(self, every=20):
        super().__init__(); self.X = None; self.F = None; self.buf = []; self.every = every; self.k = 0
    def _flush(self):
        if not self.buf: return
        X = np.vstack([b[0] for b in self.buf] + ([self.X] if self.X is not None else [])); F_ = np.vstack([b[1] for b in self.buf] + ([self.F] if self.F is not None else []))
        X, u = np.unique(X, axis=0, return_index=True); F_ = F_[u]
        nd = NonDominatedSorting().do(F_, only_non_dominated_front=True); self.X, self.F = X[nd], F_[nd]; self.buf = []
    def notify(self, algorithm):
        pop = algorithm.off if algorithm.off is not None else algorithm.pop
        G = pop.get("G"); feas = (G <= 0).all(1) if G is not None and G.size else np.ones(len(pop), bool)
        self.buf.append((np.round(pop.get("X")[feas]).astype(int), pop.get("F")[feas])); self.k += 1
        if self.k % self.every == 0: self._flush()

def run_nsga2(P, seed, wmax=WMAX, pop=200, gen=500, seeded=True, archive=True):
    rng = np.random.default_rng(seed)
    rand = MixedSampling()._do(FreqProblem2(P, wmax), pop)
    rand[:, 0] = np.maximum(rand[:, 0], 1); rand[:, -1] = np.maximum(rand[:, -1], 1)
    X0 = rand
    if seeded:
        Sd = structured_seeds(P["f"], wmax); X0 = np.vstack([Sd, rand[:pop-len(Sd)]]) if len(Sd) < pop else Sd[rng.choice(len(Sd), pop, replace=False)]
    alg = NSGA2(pop_size=pop, sampling=X0, crossover=UniformCrossover(), mutation=LevelMutation(), repair=EndpointRepair(), eliminate_duplicates=True)
    cb = ArchiveCB() if archive else None
    r = minimize(FreqProblem2(P, wmax), alg, ("n_gen", gen), seed=seed, verbose=False, callback=cb)
    if archive:
        cb.buf.append((np.round(r.X).astype(int), r.F)); cb._flush(); return cb.X, cb.F
    return np.round(r.X).astype(int), r.F
