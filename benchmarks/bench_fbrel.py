"""Benchmark tables for fbrel-lab (arXiv:2612.28071).

Run: python3 benchmarks/bench_fbrel.py
15 tables: classification r/kappa, alpha convergence, T(a) rounding,
five-cycle excess peeling vs paper bounds, zero-error skeleton,
constant-multiple counts, split-fraction scan, copy-probability scan,
allocation tradeoff, Gallager G(rho) and eq. (8), sphere-packing curves,
approach of B=log 4, exact small optima, average vs maximal and
feedback vs no feedback, random channels and list decoding.
"""
import math
import random
import sys
import time
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fbrel_lab.core import (
    allocation_tradeoff, alpha_bounds, bec, brute_force_errors, bsc,
    capacity, channel, classification, complete_graph_channel, cycle_channel,
    disjoint_rows, five_cycle, five_cycle_A, five_cycle_strategy_error,
    gallager_G, gallager_Z, kappa, list_miss_simulation, no_feedback_errors,
    noiseless, optimal_average_error, petersen_channel, prescribed_count,
    sphere_packing_grid, supports, T_of_a, w_star, z_channel,
)

CATALOG = [
    ("BSC(0.1)", bsc(F(1, 10))), ("BEC(0.3)", bec(F(3, 10))),
    ("Z(0.2)", z_channel(F(1, 5))), ("noiseless3", noiseless(3)),
    ("C5", cycle_channel(5)), ("C5+copy", five_cycle()),
    ("C7", cycle_channel(7)), ("C9", cycle_channel(9)),
    ("Petersen", petersen_channel()), ("K5-inc", complete_graph_channel(5)),
    ("K4-inc", complete_graph_channel(4)),
]


def table1():
    print("== 1. Classification: r, kappa, R_s, capacity, branch at R_s ==")
    for name, W in CATALOG:
        c = classification(W)
        print(f"{name:12s} r={c['r']} kappa={str(c['kappa']):>6s} "
              f"R_s={c['R_s']:.4f} cap={capacity(W)[0]:.4f}  {c['branch_at_Rs']}")


def table2():
    print("\n== 2. A_j/kappa^j decreasing to alpha (eq. 6) ==")
    for name, W, J in [("C5", cycle_channel(5), 12), ("C7", cycle_channel(7), 9),
                       ("C9", cycle_channel(9), 7),
                       ("Petersen", petersen_channel(), 7),
                       ("noiseless3", noiseless(3), 6)]:
        rows = alpha_bounds(W, J)
        print(name, " ".join(f"{float(r):.5f}" for _, _, r, _ in rows))


def table3():
    print("\n== 3. T(a) vs kappa*a: rounding loss kappa*a - T(a) ==")
    for name, W in [("C5+copy", five_cycle()), ("C7", cycle_channel(7)),
                    ("Petersen", petersen_channel())]:
        kap = kappa(W)
        losses = [float(kap * a - T_of_a(W, a)[0]) for a in range(1, 21)]
        print(name, "kappa=", kap, "losses", losses)


def table4():
    print("\n== 4. Five-cycle peel at M=ceil((5/2)^n): exponent -> log 32 ==")
    print("paper: 32^-n/20 <= P_av^* <= 32^(4-n) for n>=5; log32=%.4f"
          % math.log(32))
    for n in range(3, 13):
        M = prescribed_count(F(5, 2), n)
        P = five_cycle_strategy_error(M, n, policy="peel")
        print(f"n={n:2d} M={M:6d} P={float(P):.3e} "
              f"exp={-math.log(float(P))/n:.4f} "
              f"P/(32^-n/20)={float(P/(F(1,20)*F(1,32)**n)):.3f}")


def table5():
    print("\n== 5. Zero-error skeleton: peel at M=A_n (P=0) and excess ==")
    A = five_cycle_A(12)
    for n in range(1, 11):
        M = prescribed_count(F(5, 2), n)
        P = five_cycle_strategy_error(A[n], n, policy="peel")
        print(f"n={n:2d} A_n={A[n]:6d} ceil(b^n)={M:6d} "
              f"A_n/b^n={float(F(A[n])/F(5,2)**n):.4f} "
              f"excess frac={float(F(M-A[n],M)):.4f} P(A_n)={P}")


def table6():
    print("\n== 6. Constant-multiple counts: exponents by policy ==")
    print("(optimal limit at 2*ceil and n*ceil is log 4 = %.4f)" % math.log(4))
    for label, mult in [("2*ceil", lambda n: 2 * prescribed_count(F(5, 2), n)),
                        ("n*ceil", lambda n: n * prescribed_count(F(5, 2), n))]:
        for policy, kw in [("peel", {}), ("quota", {}),
                           ("split f=.6", {"orig_frac": F(3, 5)}),
                           ("split f=.7", {"orig_frac": F(7, 10)})]:
            pol = policy.split()[0]
            exps = []
            for n in (6, 8, 10):
                P = five_cycle_strategy_error(mult(n), n, policy=pol, **kw)
                exps.append(f"{-math.log(float(P))/n:.3f}")
            print(f"{label} {policy:12s} exponents n=6,8,10: {exps}")


def table7():
    print("\n== 7. Split-fraction scan (orig fraction f), exponent at n=10 ==")
    for label, mult in [("ceil", lambda n: prescribed_count(F(5, 2), n)),
                        ("2*ceil", lambda n: 2 * prescribed_count(F(5, 2), n))]:
        row = []
        for fnum in range(1, 10):
            P = five_cycle_strategy_error(mult(10), 10, policy="split",
                                          orig_frac=F(fnum, 10))
            row.append(f"f={fnum/10:.1f}:{-math.log(float(P))/10:.3f}")
        print(label, " ".join(row))


def table8():
    print("\n== 8. Copy-probability scan: peel exponent -> log(1/copy_prob) ==")
    for cp in [F(1, 2), F(1, 4), F(1, 8), F(1, 32), F(1, 128)]:
        exps = []
        for n in (6, 8, 10):
            P = five_cycle_strategy_error(prescribed_count(F(5, 2), n), n,
                                          policy="peel", copy_prob=cp)
            exps.append(f"{-math.log(float(P))/n:.3f}")
        print(f"copy_prob={str(cp):>6s} exponents {exps} "
              f"log(1/cp)={math.log(float(1/cp)):.3f}")


def table9():
    print("\n== 9. Allocation tradeoff (Sec. 5.2): cost p log32, jump 5p/2 ==")
    for p in [F(0), F(1, 5), F(2, 5), F(3, 5), F(4, 5), F(1)]:
        t = allocation_tradeoff(p)
        print(f"p={str(p):>4s} cost_rate={t['cost_rate']:.4f} "
              f"jump_mult={t['jump_multiplier']} ordinary_load={t['ordinary_load']}")
    print("uniform p=2/5: every survivor pays h*log4; split 3/5+2/5: "
          "increments 0 and h*log32, same mean, only split exits early")


def table10():
    print("\n== 10. Gallager G(rho), G(rho)/rho -> R_s, eq. (8) bounds on Z ==")
    for name, W in [("BSC(0.1)", bsc(F(1, 10))), ("C5+copy", five_cycle()),
                    ("C5", cycle_channel(5))]:
        kap = float(kappa(W))
        ws = float(w_star(W))
        m = len(W[0])
        print(name, "R_s=%.4f" % math.log(kap))
        for rho in (0.5, 1, 2, 5, 10):
            Z, _ = gallager_Z(W, rho)
            lo = ws * kap ** (-(1 + rho))
            hi = m * kap ** (-(1 + rho))
            print(f"  rho={rho:4.1f} G={-math.log(Z):.4f} "
                  f"G/rho={-math.log(Z)/rho:.4f} Z in [{lo:.2e},{hi:.2e}] "
                  f"ok={lo <= Z <= hi}")


def table11():
    print("\n== 11. Sphere-packing exponent E_sp(R) (rho grid) ==")
    rates = [0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9163, 1.0, 1.1, 1.2]
    rhos = [0.0] + [0.05 * 1.4 ** i for i in range(26)]
    for name, W in [("BSC(0.1)", bsc(F(1, 10))), ("BEC(0.3)", bec(F(3, 10))),
                    ("C5+copy", five_cycle())]:
        vals = sphere_packing_grid(W, rates, rhos=rhos)
        print(name, " ".join(f"R={R}:{min(vals[R],9.99):.3f}" for R in rates))


def table12():
    print("\n== 12. B=E_sp(R_s) approached as rho->inf: G(rho)-rho R_s -> log4 ==")
    W = five_cycle()
    Rs = math.log(2.5)
    for rho in (1, 2, 5, 10, 20, 40, 80, 160, 320):
        Z, U = gallager_Z(W, rho)
        print(f"rho={rho:4d} G-rho R_s={gallager_G(W,rho)-rho*Rs:.4f} "
              f"copy mass in U={sum(U[5:]):.4f} (log4={math.log(4):.4f})")


def table13():
    print("\n== 13. Exact optimal average error, small channels ==")
    for name, W in [("BSC(0.1)", bsc(F(1, 10))), ("BEC(0.3)", bec(F(3, 10))),
                    ("Z(0.2)", z_channel(F(1, 5)))]:
        for n in (1, 2, 3):
            print(name, "n=", n,
                  [(M, str(optimal_average_error(W, M, n)))
                   for M in range(2, 7)])


def table14():
    print("\n== 14. Average vs maximal (brute force); feedback vs none ==")
    for name, W, M, n in [("BSC(0.1)", bsc(F(1, 10)), 2, 2),
                          ("BSC(0.1)", bsc(F(1, 10)), 3, 2),
                          ("BEC(0.3)", bec(F(3, 10)), 2, 2),
                          ("Z(0.2)", z_channel(F(1, 5)), 3, 2)]:
        av, mx = brute_force_errors(W, M, n)
        print(f"{name} M={M} n={n} P_av^*={av} P_max^*={mx}")
    for name, W in [("BSC(0.1)", bsc(F(1, 10))), ("BEC(0.3)", bec(F(3, 10))),
                    ("Z(0.2)", z_channel(F(1, 5)))]:
        for M, n in [(4, 3), (5, 3), (4, 4)]:
            try:
                nf = no_feedback_errors(W, M, n)[0]
            except ValueError:
                nf = None
            print(f"{name} M={M} n={n} feedback={optimal_average_error(W,M,n)} "
                  f"no-feedback={nf}")


def table15():
    print("\n== 15. Random support channels: r vs kappa; list decoding ==")
    rng = random.Random(7)
    gaps = []
    for _ in range(300):
        d = rng.randint(3, 7)
        m = rng.randint(3, 7)
        rows = []
        for _x in range(d):
            sup = [y for y in range(m) if rng.random() < 0.45] or [rng.randrange(m)]
            row = [F(0)] * m
            for y in sup:
                row[y] = F(1, len(sup))
            rows.append(row)
        W = channel(rows)
        gaps.append((disjoint_rows(W), kappa(W)))
    print("r=1,kappa>1:", sum(1 for r, k in gaps if r == 1 and k > 1),
          " r>=2,kappa>r:", sum(1 for r, k in gaps if r >= 2 and k > r),
          " r>=2,kappa=r:", sum(1 for r, k in gaps if r >= 2 and k == r),
          " max kappa/r: %.3f" % max(float(k) / r for r, k in gaps))
    W = bsc(F(1, 10))
    for n, M, k in [(10, 16, 2), (14, 32, 3), (20, 64, 4)]:
        bound = 2 * (2 * M) * math.exp(-n * gallager_G(W, 1.0))
        sim = list_miss_simulation(W, M, n, k, 4000, seed=1)
        print(f"list BSC n={n} M={M} k={k} sim miss={sim:.4f} "
              f"Lemma 3.1 bound (rho=1)={bound:.3f}")


if __name__ == "__main__":
    t0 = time.time()
    for fn in [table1, table2, table3, table4, table5, table6, table7,
               table8, table9, table10, table11, table12, table13, table14,
               table15]:
        fn()
    print(f"\n[benchmark finished in {time.time()-t0:.1f}s]")
