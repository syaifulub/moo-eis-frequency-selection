# Extensions (revision 3): transfer-aware (distributionally robust) bias objective and instrument-aware group-structured design.
# exec after moo_lib.py

def precompute_ZJ(f, Zs):
    """As precompute_Z, plus the weighted Jacobians J (complex, [T,N,4]) and weighted residuals rho (complex, [T,N])."""
    P = precompute_Z(f, Zs); J, R = [], []
    for z, x in zip(Zs, P["X"]):
        w = 1/np.abs(z); J.append(jac_model(f, x)*w[:, None]); R.append((model(f, x)-z)*w)
    P["J"] = np.array(J); P["rho"] = np.array(R)
    H1 = P["A"].sum(1); H1 = H1+1e-12*np.trace(H1, axis1=1, axis2=2)[:, None, None]*np.eye(4)
    P["H1i"] = np.linalg.inv(H1); P["Gm"] = grad_logphys(P["X"])
    return P

def lopo_radius(P):
    """Ambiguity set from the training preparations. Directions: principal directions of the between-preparation variation of the
    mean weighted residual pattern (real-stacked, orthonormal U, components up to 99% of the variation). Radius: leave-one-preparation-out,
    the largest distance between the mean residual pattern of one preparation and that of the others."""
    g = P["bgroups"]; r = P["rho"]; ug = np.unique(g); out = []
    for e in ug: out.append(np.linalg.norm(r[g == e].mean(0)-r[g != e].mean(0)))
    Mp = np.array([r[g == e].mean(0) for e in ug]); Mp = Mp-Mp.mean(0); Ms = np.c_[Mp.real, Mp.imag]
    _, sv, Vt = np.linalg.svd(Ms, full_matrices=False); k = int(np.searchsorted(np.cumsum(sv**2)/np.sum(sv**2), 0.99)+1)
    N = r.shape[1]; U = Vt[:k].T; P["Ur"], P["Ui"] = U[:N], U[N:]
    return float(np.max(out)), np.array(out), k

def dr_sensitivity(P, W, chunk=40):
    """Per spectrum: mean over the four log-quantities of the norm of the linear map from a residual perturbation delta = U a
    (||a||_2 = 1, U from lopo_radius) to the change in (reduced - full-grid) estimate. [n,T]"""
    W = np.atleast_2d(W).astype(float); out = []
    JR, JI = P["J"].real, P["J"].imag; A = P["A"]; reg = 1e-12*np.trace(A.sum(1), axis1=1, axis2=2)
    # project the Jacobian onto the ambiguity directions: C[t,f-sum] -> [T,N,4] x [N,k] handled per frequency weight
    B1 = np.einsum("tij,tfj,fk->tik", P["H1i"], JR, P["Ur"])+np.einsum("tij,tfj,fk->tik", P["H1i"], JI, P["Ui"])
    for s in range(0, len(W), chunk):
        Wc = W[s:s+chunk]
        H = np.einsum("nf,tfij->ntij", Wc, A)+reg[None, :, None, None]*np.eye(4); Hi = np.linalg.inv(H)
        Q = np.einsum("nf,tfj,fk->ntjk", Wc, JR, P["Ur"])+np.einsum("nf,tfj,fk->ntjk", Wc, JI, P["Ui"])
        K = np.einsum("ntij,ntjk->ntik", Hi, Q)-B1[None]
        R = np.einsum("tqj,ntjk->ntqk", P["Gm"], K)
        out.append(np.sqrt((R**2).sum(-1)).mean(-1))
    return np.concatenate(out, 0)

def objectives_dr(P, W):
    """f1 time; f2 median predicted precision; f3 = max over training preparations of the median over its spectra of
    [first-order bias + eps * sensitivity], an upper bound on the bias under any residual-pattern shift of norm <= eps."""
    sd, bias = per_spec(P, W); sens = dr_sensitivity(P, W); b = bias+P["eps"]*sens; grp = P["bgroups"]
    f3 = np.max(np.stack([np.median(b[:, grp == g], axis=1) for g in np.unique(grp)], 1), 1)
    return np.c_[p_time(P, W), np.median(sd, axis=1), f3]

class FreqProblemDR(Problem):
    def __init__(self, P, wmax):
        self.P = P; super().__init__(n_var=len(P["f"]), n_obj=3, n_ieq_constr=1, xl=0, xu=wmax, vtype=int)
    def _evaluate(self, X, out, *a, **k):
        W = np.round(X).astype(float); n = (W > 0).sum(1); Fv = np.full((len(W), 3), 10.0); ok = n >= 4
        if ok.any(): Fv[ok] = objectives_dr(self.P, W[ok])
        out["F"] = Fv; out["G"] = (KMIN-n)[:, None]

def run_nsga_dr(P, seed, wmax=WMAX, pop=200, gen=300):
    rng = np.random.default_rng(seed)
    rand = MixedSampling()._do(FreqProblemDR(P, wmax), pop); rand[:, 0] = np.maximum(rand[:, 0], 1); rand[:, -1] = np.maximum(rand[:, -1], 1)
    Sd = structured_seeds(P["f"], wmax); X0 = np.vstack([Sd, rand[:pop-len(Sd)]]) if len(Sd) < pop else Sd[rng.choice(len(Sd), pop, replace=False)]
    alg = NSGA2(pop_size=pop, sampling=X0, crossover=UniformCrossover(), mutation=LevelMutation(), repair=EndpointRepair(), eliminate_duplicates=True)
    cb = ArchiveCB(); r = minimize(FreqProblemDR(P, wmax), alg, ("n_gen", gen), seed=seed, verbose=False, callback=cb)
    cb.buf.append((np.round(r.X).astype(int), r.F)); cb._flush(); return cb.X, cb.F

# ---------------- instrument-aware, group-structured design: x = [group on/off (G) | weight 1..wmax per frequency (N)]
class GroupProblem(Problem):
    def __init__(self, P, gid, wmax, fixed=(0, 8)):
        self.P = P; self.gid = np.asarray(gid); self.G = int(self.gid.max())+1; self.fixed = list(fixed); N = len(P["f"])
        xl = np.r_[np.zeros(self.G), np.ones(N)]; xu = np.r_[np.ones(self.G), np.full(N, wmax)]
        super().__init__(n_var=self.G+N, n_obj=3, n_ieq_constr=1, xl=xl, xu=xu, vtype=int)
    def decode(self, X):
        X = np.round(np.atleast_2d(X)).astype(int); on = X[:, :self.G].copy(); on[:, self.fixed] = 1
        return (on[:, self.gid]*X[:, self.G:]).astype(float)
    def _evaluate(self, X, out, *a, **k):
        W = self.decode(X); n = (W > 0).sum(1); Fv = np.full((len(W), 3), 10.0); ok = n >= KMIN
        if ok.any(): Fv[ok] = objectives2(self.P, W[ok])
        out["F"] = Fv; out["G"] = (KMIN-n)[:, None]

class GroupMutation(Mutation):
    def _do(self, problem, X, **kw):
        rng = np.random.default_rng(); X = np.round(X).astype(int).copy(); G = problem.G; N = X.shape[1]-G; wmax = int(problem.xu[-1])
        for i in range(len(X)):
            for j in np.where(rng.random(G) < 1.0/G)[0]: X[i, j] = 1-X[i, j]
            for j in np.where(rng.random(N) < 1.5/N)[0]: X[i, G+j] = int(np.clip(X[i, G+j]+rng.choice([-1, 1]), 1, wmax))
        return X

class GroupArchive(Callback):
    def __init__(self, prob, every=20):
        super().__init__(); self.prob = prob; self.X = None; self.F = None; self.buf = []; self.every = every; self.k = 0
    def _flush(self):
        if not self.buf: return
        X = np.vstack([b[0] for b in self.buf]+([self.X] if self.X is not None else [])); F_ = np.vstack([b[1] for b in self.buf]+([self.F] if self.F is not None else []))
        X, u = np.unique(X, axis=0, return_index=True); F_ = F_[u]
        nd = NonDominatedSorting().do(F_, only_non_dominated_front=True); self.X, self.F = X[nd], F_[nd]; self.buf = []
    def notify(self, algorithm):
        pop = algorithm.off if algorithm.off is not None else algorithm.pop
        G = pop.get("G"); feas = (G <= 0).all(1) if G is not None and G.size else np.ones(len(pop), bool)
        self.buf.append((np.round(self.prob.decode(pop.get("X")[feas])).astype(int), pop.get("F")[feas])); self.k += 1
        if self.k % self.every == 0: self._flush()

def run_group_nsga(P, gid, seed, wmax=WMAX, pop=200, gen=250):
    import itertools
    rng = np.random.default_rng(seed); prob = GroupProblem(P, gid, wmax); G = prob.G; N = len(P["f"])
    S = []   # seeds: every whole-group subset with unit weights, and with density weights inside groups (qweights of the kept set)
    free = [g for g in range(G) if g not in prob.fixed]
    for bits in itertools.product([0, 1], repeat=len(free)):
        on = np.ones(G, int); on[free] = bits; S.append(np.r_[on, np.ones(N, int)])
    S = np.array(S); rnd = np.c_[rng.integers(0, 2, (pop, G)), rng.integers(1, wmax+1, (pop, N))]
    X0 = np.vstack([S, rnd[:pop-len(S)]]) if len(S) < pop else S[rng.choice(len(S), pop, replace=False)]
    cb = GroupArchive(prob)
    alg = NSGA2(pop_size=pop, sampling=X0, crossover=UniformCrossover(), mutation=GroupMutation(), eliminate_duplicates=True)
    r = minimize(prob, alg, ("n_gen", gen), seed=seed, verbose=False, callback=cb)
    cb.buf.append((np.round(prob.decode(r.X)).astype(int), r.F)); cb._flush(); return cb.X, cb.F
