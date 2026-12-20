"""Exact simulation of fixed-length feedback reliability (arXiv:2612.28071).

Yi Zong, "Fixed-Length Feedback Reliability of Finite Discrete Memoryless
Channels" (17 Dec 2026).  The paper determines, for every finite DMC with
noiseless causal output feedback and prescribed message count
M_n = ceil(exp(nR)), the common limit of the optimal average and maximal
error exponents.  With r = max number of pairwise-disjoint row supports and
kappa the fractional packing number (1/kappa = min_U max_y sum_{x ni y} U_x),
R_s = log kappa:

  r = 1                     -> smoothed record-game value E^+(W, R)
  r >= 2, R < R_s           -> +infinity (zero error)
  r >= 2, R > R_s           -> sphere-packing exponent E_sp(W, R)
  2 <= r = kappa, R = R_s   -> +infinity
  2 <= r < kappa, R = R_s   -> critical value E_c(W) from rational LP tests

Five-cycle channel: five vertices, each supplies an ordinary input (either
incident edge, prob 1/2 each) and a copy (same edges with total prob 1/32,
else a special symbol z).  At limiting rate log(5/2) the counts A_n (largest
zero-error), ceil((5/2)^n) and n*ceil((5/2)^n) give exponents
+infinity, log 32 and log 4 respectively.

This module implements, with exact Fraction arithmetic wherever the object
is rational:
  * row supports, r, and kappa via an exact rational simplex LP (with the
    dual optimal output law Q, min_x Q(S_x) = 1/kappa);
  * T(a) = max integer packing with per-output load <= a (branch and bound
    on the LP relaxation) and the zero-error recursion A_{j+1} = T(A_j),
    A_j / kappa^j decreasing to alpha;
  * Gallager's Z(rho), G(rho) and the sphere-packing exponent E_sp(R)
    numerically (convex minimisation over the input simplex);
  * exact optimal average error for tiny channels by DP over message
    weight vectors, exact brute-force strategies (average and maximal)
    for very small parameters, and exact no-feedback optima;
  * explicit five-cycle feedback strategies evaluated exactly by group DP
    over (per-message probability mass, count) states: excess peeling
    (zero-error skeleton + copy inputs for the excess), proportional
    split allocations, and quota allocations.
Standard library only.
"""
from __future__ import annotations

import itertools
import math
import random
from fractions import Fraction
from functools import lru_cache

F = Fraction


# --------------------------------------------------------------------------
# Channels
# --------------------------------------------------------------------------

def channel(rows):
    """Validate and freeze a channel: tuple of rows of Fractions summing to 1."""
    rows = tuple(tuple(F(v) for v in row) for row in rows)
    if not rows or not rows[0]:
        raise ValueError("empty channel")
    m = len(rows[0])
    for row in rows:
        if len(row) != m:
            raise ValueError("ragged channel")
        if any(v < 0 for v in row) or sum(row) != 1:
            raise ValueError("rows must be probability laws")
    return rows


def supports(W):
    return tuple(frozenset(y for y, v in enumerate(row) if v > 0) for row in W)


def w_star(W):
    return min(v for row in W for v in row if v > 0)


def bsc(p):
    p = F(p)
    return channel([[1 - p, p], [p, 1 - p]])


def bec(eps):
    eps = F(eps)
    return channel([[1 - eps, 0, eps], [0, 1 - eps, eps]])


def z_channel(p):
    p = F(p)
    return channel([[1, 0], [p, 1 - p]])


def noiseless(q):
    return channel([[F(1) if i == j else F(0) for j in range(q)]
                    for i in range(q)])


def cycle_channel(k, copy=False, copy_prob=F(1, 32)):
    """Odd/even cycle: vertex inputs, edge outputs (edge v joins v, v+1).

    With copy=True each vertex also supplies a copy input emitting the two
    incident edges with total probability copy_prob and z otherwise.
    """
    rows = []
    m = k + (1 if copy else 0)
    for v in range(k):
        row = [F(0)] * m
        row[(v - 1) % k] += F(1, 2)
        row[v] += F(1, 2)
        rows.append(row)
    if copy:
        for v in range(k):
            row = [F(0)] * m
            row[(v - 1) % k] += copy_prob / 2
            row[v] += copy_prob / 2
            row[k] += 1 - copy_prob
            rows.append(row)
    return channel(rows)


def five_cycle(copy_prob=F(1, 32)):
    return cycle_channel(5, copy=True, copy_prob=copy_prob)


def graph_incidence_channel(edges, n_vertices):
    """Vertex inputs, edge outputs, uniform over incident edges."""
    rows = []
    for v in range(n_vertices):
        inc = [i for i, (a, b) in enumerate(edges) if a == v or b == v]
        row = [F(0)] * len(edges)
        for i in inc:
            row[i] = F(1, len(inc))
        rows.append(row)
    return channel(rows)


def petersen_channel():
    outer = [(i, (i + 1) % 5) for i in range(5)]
    spokes = [(i, i + 5) for i in range(5)]
    inner = [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
    return graph_incidence_channel(outer + spokes + inner, 10)


def complete_graph_channel(d):
    edges = [(i, j) for i in range(d) for j in range(i + 1, d)]
    return graph_incidence_channel(edges, d)


# --------------------------------------------------------------------------
# Exact rational LP: max c.x subject to A x <= b, x >= 0, b >= 0 (simplex)
# --------------------------------------------------------------------------

def lp_max(c, A, b):
    """Exact simplex (Bland's rule).  Returns (value, x, duals).

    duals are shadow prices of the rows of A (optimal dual solution).
    Requires b >= 0 so the slack basis is feasible.
    """
    n = len(c)
    m = len(A)
    if any(v < 0 for v in b):
        raise ValueError("lp_max needs b >= 0")
    # tableau rows: constraints; columns: x (n), slack (m), rhs
    T = []
    for i in range(m):
        row = [F(A[i][j]) for j in range(n)] + \
              [F(1) if k == i else F(0) for k in range(m)] + [F(b[i])]
        T.append(row)
    basis = [n + i for i in range(m)]
    obj = [-F(v) for v in c] + [F(0)] * (m + 1)  # maximise: negative coeffs
    while True:
        # Bland: smallest index with negative reduced cost
        enter = None
        for j in range(n + m):
            if obj[j] < 0:
                enter = j
                break
        if enter is None:
            break
        leave = None
        best_ratio = None
        for i in range(m):
            if T[i][enter] > 0:
                ratio = T[i][-1] / T[i][enter]
                if (best_ratio is None or ratio < best_ratio
                        or (ratio == best_ratio and basis[i] < basis[leave])):
                    best_ratio = ratio
                    leave = i
        if leave is None:
            raise ValueError("LP unbounded")
        piv = T[leave][enter]
        T[leave] = [v / piv for v in T[leave]]
        for i in range(m):
            if i != leave and T[i][enter] != 0:
                f = T[i][enter]
                T[i] = [a - f * t for a, t in zip(T[i], T[leave])]
        if obj[enter] != 0:
            f = obj[enter]
            obj = [a - f * t for a, t in zip(obj, T[leave])]
        basis[leave] = enter
    x = [F(0)] * n
    for i in range(m):
        if basis[i] < n:
            x[basis[i]] = T[i][-1]
    duals = [obj[n + i] for i in range(m)]
    return obj[-1], x, duals


def disjoint_rows(W):
    """r = largest number of inputs with pairwise disjoint supports."""
    sup = supports(W)
    d = len(sup)
    best = 0
    for mask in range(1 << d):
        used = set()
        ok = True
        cnt = 0
        for i in range(d):
            if mask >> i & 1:
                if used & sup[i]:
                    ok = False
                    break
                used |= sup[i]
                cnt += 1
        if ok:
            best = max(best, cnt)
    return best


def kappa_and_dual(W):
    """kappa = max sum U_x s.t. per-output load <= 1; dual Q with
    min_x Q(S_x) = 1/kappa, sum Q = 1 (Q = duals / kappa)."""
    sup = supports(W)
    d = len(W)
    m = len(W[0])
    A = [[F(1) if y in sup[x] else F(0) for x in range(d)] for y in range(m)]
    val, U, duals = lp_max([F(1)] * d, A, [F(1)] * m)
    Q = [v / val for v in duals] if val > 0 else [F(0)] * m
    return val, U, Q


def kappa(W):
    return kappa_and_dual(W)[0]


def classification(W):
    """Branch of Theorem 1 at R = R_s (and the data deciding it)."""
    r = disjoint_rows(W)
    kap = kappa(W)
    if r == 1:
        branch = "r=1: smoothed record game E^+(W,R) for every R>0"
    elif F(r) == kap:
        branch = "2<=r=kappa: zero error persists at R_s"
    else:
        branch = "2<=r<kappa: critical value E_c(W) at R_s (LP tests)"
    return {"r": r, "kappa": kap, "R_s": math.log(float(kap)) if kap > 0 else 0.0,
            "branch_at_Rs": branch}


# --------------------------------------------------------------------------
# Zero-error counting: T(a) integer packing and A_j recursion
# --------------------------------------------------------------------------

def _ilp_packing(sup, a):
    """max sum n_x, n integer >= 0, per-output sum_{x ni y} n_x <= a.

    Branch and bound on the exact LP relaxation.
    """
    d = len(sup)
    m = max((max(s) for s in sup if s), default=-1) + 1
    A = [[F(1) if y in sup[x] else F(0) for x in range(d)] for y in range(m)]
    best = [0, None]

    def rec(lo, hi):
        # substitute n = lo + u, 0 <= u <= hi-lo
        rhs = []
        for y in range(m):
            load = sum(A[y][x] * lo[x] for x in range(d))
            if load > a:
                return
            rhs.append(F(a - load))
        rows = A + [[F(1) if j == x else F(0) for j in range(d)]
                    for x in range(d)]
        bvec = rhs + [F(hi[x] - lo[x]) for x in range(d)]
        val, u, _ = lp_max([F(1)] * d, rows, bvec)
        total = sum(lo) + val
        if total <= best[0]:
            return
        # feasible incumbent: floor the LP point, then greedily fill
        cand = [lo[x] + int(u[x]) for x in range(d)]
        loads = [sum(A[y][x] * cand[x] for x in range(d)) for y in range(m)]
        improved = True
        while improved:
            improved = False
            for x in range(d):
                if cand[x] < hi[x] and all(loads[y] < a for y in sup[x]):
                    cand[x] += 1
                    for y in sup[x]:
                        loads[y] += 1
                    improved = True
        if sum(cand) > best[0]:
            best[0] = sum(cand)
            best[1] = cand
        if int(total) <= best[0]:
            return
        frac = [x for x in range(d) if u[x].denominator != 1]
        if not frac:
            cand = [lo[x] + int(u[x]) for x in range(d)]
            if sum(cand) > best[0]:
                best[0] = sum(cand)
                best[1] = cand
            return
        x = frac[0]
        fl = int(u[x])
        hi2 = hi[:]
        hi2[x] = lo[x] + fl
        rec(lo, hi2)
        lo2 = lo[:]
        lo2[x] = lo[x] + fl + 1
        if lo2[x] <= hi[x]:
            rec(lo2, hi)

    rec([0] * d, [a] * d)
    return best[0], best[1]


def T_of_a(W, a):
    """T(a) from eq. (5): integer packing value and an optimiser."""
    return _ilp_packing(supports(W), a)


def zero_error_counts(W, J):
    """A_0..A_J with A_0=1, A_{j+1}=T(A_j)."""
    sup = supports(W)
    A = [1]
    for _ in range(J):
        A.append(_ilp_packing(sup, A[-1])[0])
    return A


def alpha_bounds(W, J):
    """A_j/kappa^j (decreasing to alpha) and the eq. (6) lower bound."""
    kap = kappa(W)
    A = zero_error_counts(W, J)
    d = len(W)
    out = []
    for j, aj in enumerate(A):
        ratio = F(aj) / kap ** j if j else F(1)
        lower = (F(aj) - F(d) / (kap - 1)) / kap ** j if kap > 1 and j else None
        out.append((j, aj, ratio, lower))
    return out


# --------------------------------------------------------------------------
# Sphere packing: Z(rho), G(rho), E_sp(R)  (numeric, convex in U)
# --------------------------------------------------------------------------

def _logz_of_U(Wf, U, rho):
    """log Z(U) computed stably (s_y^p underflows for large rho)."""
    p = 1.0 + rho
    xi = 1.0 / p
    terms = []
    for y in range(len(Wf[0])):
        s = sum(U[x] * (Wf[x][y] ** xi if Wf[x][y] > 0 else 0.0)
                for x in range(len(Wf)))
        if s > 0:
            terms.append(p * math.log(s))
    if not terms:
        return -math.inf
    mx = max(terms)
    return mx + math.log(sum(math.exp(t - mx) for t in terms))


def gallager_Z(W, rho):
    """Z(rho) = min_U sum_y (sum_x U_x W_x(y)^{1/(1+rho)})^{1+rho}.

    Exponentiated-gradient minimisation over the simplex (convex),
    several restarts; returns (Z, U).
    """
    Wf = [[float(v) for v in row] for row in W]
    d = len(Wf)
    if rho == 0:
        return 1.0, [1.0 / d] * d
    p = 1.0 + rho
    xi = 1.0 / p
    best = None
    starts = [[1.0 / d] * d]
    for x in range(d):
        u = [0.02 / max(d - 1, 1)] * d
        u[x] = 0.98
        starts.append(u)
    for U0 in starts:
        U = U0[:]
        step = 0.5
        cur = _logz_of_U(Wf, U, rho)
        for it in range(4000):
            # gradient
            grad = [0.0] * d
            ss = []
            for y in range(len(Wf[0])):
                ss.append(sum(U[x] * (Wf[x][y] ** xi if Wf[x][y] > 0 else 0.0)
                              for x in range(d)))
            terms = [p * math.log(s) if s > 0 else -math.inf for s in ss]
            mx = max(terms)
            ws = [math.exp(t - mx) if t > -math.inf else 0.0 for t in terms]
            wtot = sum(ws)
            for y in range(len(Wf[0])):
                if ss[y] <= 0 or ws[y] == 0:
                    continue
                coef = p * (ws[y] / wtot) / ss[y]
                for x in range(d):
                    if Wf[x][y] > 0:
                        grad[x] += coef * Wf[x][y] ** xi
            improved = False
            gmean = sum(U[x] * grad[x] for x in range(d))
            gscale = max(abs(grad[x] - gmean) for x in range(d)) or 1.0
            for _ in range(40):
                V = [U[x] * math.exp(-step * (grad[x] - gmean) / gscale)
                     for x in range(d)]
                tot = sum(V)
                V = [v / tot for v in V]
                val = _logz_of_U(Wf, V, rho)
                if val < cur - 1e-15:
                    U, cur = V, val
                    step *= 1.3
                    improved = True
                    break
                step *= 0.5
                if step < 1e-13:
                    break
            if not improved:
                break
        if best is None or cur < best[0]:
            best = (cur, U)
    return math.exp(best[0]), best[1]


def gallager_G(W, rho):
    _, U = gallager_Z(W, rho)
    Wf = [[float(v) for v in row] for row in W]
    return -_logz_of_U(Wf, U, rho)


def sphere_packing(W, R, rho_max=60.0):
    """E_sp(W,R) = sup_{rho>=0} G(rho) - rho R (golden section; concave)."""
    def f(rho):
        return gallager_G(W, rho) - rho * R
    lo, hi = 0.0, rho_max
    gr = (math.sqrt(5) - 1) / 2
    x1 = hi - gr * (hi - lo)
    x2 = lo + gr * (hi - lo)
    f1, f2 = f(x1), f(x2)
    for _ in range(40):
        if f1 < f2:
            lo = x1
            x1, f1 = x2, f2
            x2 = lo + gr * (hi - lo)
            f2 = f(x2)
        else:
            hi = x2
            x2, f2 = x1, f1
            x1 = hi - gr * (hi - lo)
            f1 = f(x1)
    rho = (lo + hi) / 2
    return max(f(rho), 0.0), rho

def sphere_packing_grid(W, rates, rhos=None):
    """E_sp(W,R) for several R from one geometric rho grid (lower bound
    on the supremum, tight when the grid is fine)."""
    if rhos is None:
        rhos = [0.0] + [0.05 * 1.25 ** i for i in range(48)]
    Gs = [(rho, gallager_G(W, rho)) for rho in rhos]
    return {R: max(G - rho * R for rho, G in Gs) for R in rates}


def capacity(W):
    """Shannon capacity (feedback does not increase it), Blahut-Arimoto."""
    Wf = [[float(v) for v in row] for row in W]
    d, m = len(Wf), len(Wf[0])
    U = [1.0 / d] * d
    for _ in range(2000):
        Q = [sum(U[x] * Wf[x][y] for x in range(d)) for y in range(m)]
        newU = []
        for x in range(d):
            s = 0.0
            for y in range(m):
                if Wf[x][y] > 0 and Q[y] > 0:
                    s += Wf[x][y] * math.log(Wf[x][y] / Q[y])
            newU.append(U[x] * math.exp(s))
        tot = sum(newU)
        newU = [v / tot for v in newU]
        if max(abs(a - b) for a, b in zip(newU, U)) < 1e-13:
            U = newU
            break
        U = newU
    Q = [sum(U[x] * Wf[x][y] for x in range(d)) for y in range(m)]
    cap = sum(U[x] * Wf[x][y] * math.log(Wf[x][y] / Q[y])
              for x in range(d) for y in range(m)
              if Wf[x][y] > 0 and Q[y] > 0)
    return cap, U


# --------------------------------------------------------------------------
# Exact optimal errors for tiny channels
# --------------------------------------------------------------------------

def optimal_average_error(W, M, n):
    """Exact P_av^*(n, M) by DP over sorted message-weight vectors.

    State: weights (unnormalised posterior masses, summing to the reach
    probability).  Encoder assigns an input to each message; equal-weight
    messages are symmetry-broken.  Terminal error mass = sum - max.
    Feasible for small |X|^M and n.
    """
    d, m = len(W), len(W[0])

    @lru_cache(maxsize=None)
    def rec(state, steps):
        if steps == 0 or len(state) <= 1:
            return sum(state) - (max(state) if state else F(0))
        best = None
        # assignments with nondecreasing inputs inside equal-weight runs
        def gen(i, cur):
            if i == len(state):
                yield tuple(cur)
                return
            lo = cur[i - 1] if i and state[i] == state[i - 1] else 0
            for x in range(lo, d):
                cur.append(x)
                yield from gen(i + 1, cur)
                cur.pop()
        for assign in gen(0, []):
            total = F(0)
            for y in range(m):
                child = tuple(sorted(
                    (state[j] * W[assign[j]][y] for j in range(len(state))
                     if W[assign[j]][y] > 0), reverse=True))
                if child:
                    total += rec(child, steps - 1)
            if best is None or total < best:
                best = total
                if best == 0:
                    break
        return best

    return rec(tuple([F(1, M)] * M), n)


def brute_force_errors(W, M, n):
    """Exact (P_av^*, P_max^*) by enumerating all feedback strategies and
    decoders.  Only for tiny parameters (guarded)."""
    d, m = len(W), len(W[0])
    histories = [()]
    levels = [[()]]
    for _ in range(n):
        nxt = [h + (y,) for h in levels[-1] for y in range(m)]
        levels.append(nxt)
    nodes = [h for lev in levels[:-1] for h in lev]
    leaves = levels[-1]
    n_assign = (d ** M) ** len(nodes)
    if n_assign > 300000:
        raise ValueError("brute force too large")
    best_av = None
    best_max = None
    for strat in itertools.product(range(d), repeat=M * len(nodes)):
        # f[node][j]
        f = {}
        for i, h in enumerate(nodes):
            f[h] = strat[i * M:(i + 1) * M]
        # leaf likelihoods per message
        lik = [[F(1)] * len(leaves) for _ in range(M)]
        for li, leaf in enumerate(leaves):
            for j in range(M):
                p = F(1)
                for t in range(n):
                    p *= W[f[leaf[:t]][j]][leaf[t]]
                    if p == 0:
                        break
                lik[j][li] = p
        # average: decode argmax per leaf
        correct = sum(max(lik[j][li] for j in range(M))
                      for li in range(len(leaves)))
        pav = 1 - correct / M
        if best_av is None or pav < best_av:
            best_av = pav
        # maximal: choose leaf labels minimising max conditional error
        if M ** len(leaves) * n_assign <= 2000000:
            for labels in itertools.product(range(M), repeat=len(leaves)):
                cov = [F(0)] * M
                for li, lab in enumerate(labels):
                    cov[lab] += lik[lab][li]
                pmax = 1 - min(cov)
                if best_max is None or pmax < best_max:
                    best_max = pmax
    return best_av, best_max


def no_feedback_errors(W, M, n):
    """Exact no-feedback (P_av^*, P_max^*) by enumerating ordered codebooks."""
    d, m = len(W), len(W[0])
    words = list(itertools.product(range(d), repeat=n))
    leaves = list(itertools.product(range(m), repeat=n))
    if len(words) ** M > 200000:
        raise ValueError("codebook enumeration too large")
    lik_word = []
    for w in words:
        row = []
        for leaf in leaves:
            p = F(1)
            for t in range(n):
                p *= W[w[t]][leaf[t]]
            row.append(p)
        lik_word.append(row)
    best_av = best_max = None
    for book in itertools.product(range(len(words)), repeat=M):
        lik = [lik_word[book[j]] for j in range(M)]
        correct = sum(max(lik[j][li] for j in range(M))
                      for li in range(len(leaves)))
        pav = 1 - correct / M
        if best_av is None or pav < best_av:
            best_av = pav
        if M ** len(leaves) * len(words) ** M <= 2000000:
            for labels in itertools.product(range(M), repeat=len(leaves)):
                cov = [F(0)] * M
                for li, lab in enumerate(labels):
                    cov[lab] += lik[lab][li]
                pmax = 1 - min(cov)
                if best_max is None or pmax < best_max:
                    best_max = pmax
    return best_av, best_max


def list_miss_simulation(W, M, n, k, trials, seed=0):
    """Monte Carlo list-decoding miss probability for random codebooks
    drawn i.i.d. uniform inputs (Lemma 3.1 setting, uniform U)."""
    rng = random.Random(seed)
    d, m = len(W), len(W[0])
    Wf = [[float(v) for v in row] for row in W]
    misses = 0
    for _ in range(trials):
        book = [[rng.randrange(d) for _ in range(n)] for _ in range(2 * M)]
        true = rng.randrange(2 * M)
        out = []
        for t in range(n):
            r = rng.random()
            acc = 0.0
            y = m - 1
            for yy in range(m):
                acc += Wf[book[true][t]][yy]
                if r < acc:
                    y = yy
                    break
            out.append(y)
        scores = []
        for j in range(2 * M):
            s = 0.0
            for t in range(n):
                p = Wf[book[j][t]][out[t]]
                s += math.log(p) if p > 0 else -1e18
            scores.append(s)
        rank = sum(1 for j in range(2 * M)
                   if scores[j] > scores[true]
                   or (scores[j] == scores[true] and j < true))
        if rank >= k:
            misses += 1
    return misses / trials


# --------------------------------------------------------------------------
# Five-cycle explicit strategies (exact group DP)
# --------------------------------------------------------------------------

def five_cycle_A(J):
    A = [1]
    for _ in range(J):
        A.append(5 * A[-1] // 2)
    return A


@lru_cache(maxsize=None)
def _pattern5(total):
    """Vertex counts summing to total minimising the largest adjacent pair
    sum (the edge-child load).  Max pair = ceil(2*total/5)."""
    base = total // 5
    best = None
    for off in itertools.product(range(-2, 4), repeat=5):
        mm = tuple(base + o for o in off)
        if sum(mm) != total or min(mm) < 0:
            continue
        pairs = [mm[v] + mm[(v + 1) % 5] for v in range(5)]
        score = (max(pairs), sum(p * p for p in pairs))
        if best is None or score < best[0]:
            best = (score, mm)
    return best[1]


def _distribute5(groups, total):
    """groups: [(mass, count)]; returns matrix rows over 5 vertices with
    row sums = counts, column sums = _pattern5(total), near-proportional."""
    slots = list(_pattern5(total))
    out = []
    remaining = total
    for mass, count in groups:
        row = [0] * 5
        if remaining > 0 and count > 0:
            raw = [F(count * s, remaining) for s in slots]
            row = [min(int(r), slots[v]) for v, r in enumerate(raw)]
            left = count - sum(row)
            order = sorted(range(5), key=lambda v: -(raw[v] - int(raw[v])))
            while left > 0:
                progressed = False
                for v in order:
                    if left == 0:
                        break
                    if row[v] < slots[v]:
                        row[v] += 1
                        left -= 1
                        progressed = True
                if not progressed:
                    break
        out.append(row)
        slots = [s - r for s, r in zip(slots, row)]
        remaining -= count
    return out


def five_cycle_strategy_error(M, n, policy="peel", orig_frac=F(3, 5),
                              copy_prob=F(1, 32)):
    """Exact average error of an explicit feedback strategy on the
    five-cycle channel, by DP over (mass, count) groups.

    policy="peel": at a node with s steps left, the A_s highest-mass
        messages use ordinary inputs in the zero-error pattern, the excess
        uses copy inputs.  Achieves P=0 for M=A_n and exponent -> log 32
        (for copy_prob=1/32) at M=ceil((5/2)^n).
    policy="split": every group splits orig_frac ordinary / rest copy.
    policy="quota": orig quota = max(A_s, orig_frac * total), highest
        mass first.
    policy="orig"/"copy": only ordinary / only copy inputs.
    """
    A = five_cycle_A(n + 1)
    edge_copy = copy_prob / 2
    z_prob = 1 - copy_prob

    @lru_cache(maxsize=None)
    def correct(state, steps):
        if steps == 0:
            return max(m for m, c in state) if state else F(0)
        total = sum(c for m, c in state)
        og, cg = [], []
        if policy == "orig":
            og = list(state)
        elif policy == "copy":
            cg = list(state)
        elif policy == "split":
            for mass, count in sorted(state, reverse=True):
                o = int(orig_frac * count + F(1, 2))
                o = max(0, min(count, o))
                if o:
                    og.append((mass, o))
                if count - o:
                    cg.append((mass, count - o))
        elif policy in ("peel", "quota"):
            if policy == "peel":
                quota = min(total, A[steps])
            else:
                quota = min(total, max(A[steps],
                                       int(orig_frac * total + F(1, 2))))
            for mass, count in sorted(state, reverse=True):
                o = min(count, quota)
                quota -= o
                if o:
                    og.append((mass, o))
                if count - o:
                    cg.append((mass, count - o))
        else:
            raise ValueError(policy)
        children = [dict() for _ in range(6)]
        for groups, is_copy in ((og, False), (cg, True)):
            tot = sum(c for _, c in groups)
            if tot == 0:
                continue
            mat = _distribute5(groups, tot)
            for (mass, count), row in zip(groups, mat):
                for v, cnt in enumerate(row):
                    if not cnt:
                        continue
                    if not is_copy:
                        for e in ((v - 1) % 5, v):
                            nm = mass / 2
                            children[e][nm] = children[e].get(nm, 0) + cnt
                    else:
                        for e in ((v - 1) % 5, v):
                            nm = mass * edge_copy
                            children[e][nm] = children[e].get(nm, 0) + cnt
                        nm = mass * z_prob
                        children[5][nm] = children[5].get(nm, 0) + cnt
        return sum(correct(tuple(sorted(ch.items())), steps - 1)
                   for ch in children if ch)

    return 1 - correct(((F(1, M), M),), n)


def allocation_tradeoff(p):
    """Five-cycle allocation accounting (Section 5.2 of the paper):
    copy fraction p (spread uniformly) has ordinary cost rate p*log 32
    and jump (z-child) multiplier 5p/2 in units of (5/2)^{j-1}."""
    p = F(p)
    return {"p": p, "cost_rate": float(p) * math.log(32),
            "jump_multiplier": F(5, 2) * p,
            "ordinary_load": F(2, 5)}  # edge child keeps 2/5 of the count


def prescribed_count(kap, n):
    """ceil(kappa^n) for rational kappa, exact."""
    v = kap ** n
    return -(-v.numerator // v.denominator)
