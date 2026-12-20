import math
import sys
import unittest
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fbrel_lab.core import (
    allocation_tradeoff, alpha_bounds, bec, brute_force_errors, bsc, capacity,
    channel, classification, complete_graph_channel, cycle_channel,
    disjoint_rows, five_cycle, five_cycle_A, five_cycle_strategy_error,
    gallager_G, gallager_Z, kappa, kappa_and_dual, list_miss_simulation,
    lp_max, no_feedback_errors, noiseless, optimal_average_error,
    petersen_channel, prescribed_count, sphere_packing, supports, T_of_a,
    w_star, z_channel, zero_error_counts,
)


class TestLPAndKappa(unittest.TestCase):
    def test_lp_max_simple(self):
        val, x, duals = lp_max([F(1), F(1)],
                               [[F(1), F(2)], [F(2), F(1)]], [F(4), F(4)])
        self.assertEqual(val, F(8, 3))
        self.assertEqual(x, [F(4, 3), F(4, 3)])

    def test_kappa_catalog(self):
        cases = [(bsc(F(1, 10)), 1, F(1)), (bec(F(3, 10)), 1, F(1)),
                 (z_channel(F(1, 5)), 1, F(1)), (noiseless(3), 3, F(3)),
                 (cycle_channel(5), 2, F(5, 2)), (five_cycle(), 2, F(5, 2)),
                 (cycle_channel(7), 3, F(7, 2)), (cycle_channel(9), 4, F(9, 2)),
                 (petersen_channel(), 4, F(5)),
                 (complete_graph_channel(5), 1, F(5, 2)),
                 (complete_graph_channel(4), 1, F(2))]
        for W, r, kap in cases:
            self.assertEqual(disjoint_rows(W), r)
            self.assertEqual(kappa(W), kap)

    def test_dual_Q(self):
        for W in [five_cycle(), petersen_channel(), cycle_channel(7),
                  complete_graph_channel(5)]:
            kap, U, Q = kappa_and_dual(W)
            self.assertEqual(sum(Q), 1)
            self.assertEqual(min(sum(Q[y] for y in s) for s in supports(W)),
                             1 / kap)
            loads = [sum(U[x] for x in range(len(W)) if y in supports(W)[x])
                     for y in range(len(W[0]))]
            self.assertTrue(all(load <= 1 for load in loads))
            self.assertEqual(sum(U), kap)

    def test_classification_branches(self):
        self.assertIn("r=1", classification(bsc(F(1, 10)))["branch_at_Rs"])
        self.assertIn("r=kappa", classification(noiseless(3))["branch_at_Rs"])
        self.assertIn("r<kappa", classification(five_cycle())["branch_at_Rs"])


class TestZeroError(unittest.TestCase):
    def test_T_five_cycle(self):
        W = five_cycle()
        self.assertEqual([T_of_a(W, a)[0] for a in range(1, 11)],
                         [2, 5, 7, 10, 12, 15, 17, 20, 22, 25])
        for a in range(1, 21):
            self.assertEqual(T_of_a(W, a)[0], 5 * a // 2)

    def test_T_bounds(self):
        for W in [cycle_channel(7), petersen_channel(), complete_graph_channel(5)]:
            kap = kappa(W)
            d = len(W)
            for a in range(1, 15):
                t = T_of_a(W, a)[0]
                self.assertLessEqual(F(t), kap * a)
                self.assertGreaterEqual(F(t), kap * a - d)

    def test_A_sequences(self):
        self.assertEqual(zero_error_counts(five_cycle(), 8),
                         [1, 2, 5, 12, 30, 75, 187, 467, 1167])
        self.assertEqual(zero_error_counts(cycle_channel(7), 6),
                         [1, 3, 10, 35, 122, 427, 1494])
        self.assertEqual(zero_error_counts(petersen_channel(), 5),
                         [1, 4, 20, 100, 500, 2500])
        self.assertEqual(zero_error_counts(bsc(F(1, 10)), 4), [1, 1, 1, 1, 1])

    def test_alpha_decreasing(self):
        for W, J in [(cycle_channel(5), 10), (cycle_channel(7), 8)]:
            ratios = [r for _, _, r, _ in alpha_bounds(W, J)]
            self.assertTrue(all(ratios[i] >= ratios[i + 1]
                                for i in range(len(ratios) - 1)))
        # Petersen alpha is exactly 4/5
        ratios = [r for _, _, r, _ in alpha_bounds(petersen_channel(), 6)]
        self.assertTrue(all(r == F(4, 5) for r in ratios[1:]))


class TestSpherePacking(unittest.TestCase):
    def test_G_bsc_closed_form(self):
        W = bsc(F(1, 10))
        for rho in (0.5, 1, 2, 5):
            p = 1 + rho
            xi = 1 / p
            Z = 2 * (0.5 * (0.9 ** xi + 0.1 ** xi)) ** p
            self.assertAlmostEqual(gallager_G(W, rho), -math.log(Z), places=6)

    def test_G_cycle_linear(self):
        # C5 without copy: G(rho) = rho * log(5/2) exactly
        W = cycle_channel(5)
        for rho in (0.5, 1, 3):
            self.assertAlmostEqual(gallager_G(W, rho), rho * math.log(2.5),
                                   places=6)

    def test_eq8_bounds(self):
        for W in [bsc(F(1, 10)), five_cycle(), bec(F(3, 10))]:
            kap = float(kappa(W))
            ws = float(w_star(W))
            m = len(W[0])
            for rho in (0.5, 1, 2, 5):
                Z, _ = gallager_Z(W, rho)
                self.assertLessEqual(ws * kap ** (-(1 + rho)), Z * (1 + 1e-9))
                self.assertLessEqual(Z, m * kap ** (-(1 + rho)) * (1 + 1e-9))

    def test_B_approaches_log4(self):
        W = five_cycle()
        Rs = math.log(2.5)
        vals = [gallager_G(W, rho) - rho * Rs for rho in (5, 20, 80, 320)]
        self.assertTrue(all(vals[i] < vals[i + 1] for i in range(3)))
        self.assertLess(vals[-1], math.log(4))
        self.assertGreater(vals[-1], 1.34)

    def test_capacity(self):
        self.assertAlmostEqual(capacity(bsc(F(1, 10)))[0],
                               math.log(2) - (-0.1 * math.log(0.1)
                                              - 0.9 * math.log(0.9)), places=6)
        self.assertAlmostEqual(capacity(bec(F(3, 10)))[0],
                               0.7 * math.log(2), places=6)
        self.assertAlmostEqual(capacity(cycle_channel(5))[0], math.log(2.5),
                               places=6)
        self.assertGreater(capacity(five_cycle())[0], math.log(2.5))

    def test_sphere_packing_bsc(self):
        W = bsc(F(1, 10))
        e1, _ = sphere_packing(W, 0.1)
        e2, _ = sphere_packing(W, 0.2)
        self.assertGreater(e1, e2)
        self.assertGreater(e2, 0)
        e3, _ = sphere_packing(W, 0.5)  # above capacity
        self.assertLess(e3, 1e-6)


class TestExactOptima(unittest.TestCase):
    def test_dp_matches_brute(self):
        for W, M, n in [(bsc(F(1, 10)), 2, 2), (bsc(F(1, 10)), 3, 2),
                        (bec(F(3, 10)), 2, 2), (z_channel(F(1, 5)), 3, 2)]:
            av, mx = brute_force_errors(W, M, n)
            self.assertEqual(av, optimal_average_error(W, M, n))
            self.assertGreaterEqual(mx, av)

    def test_zero_error_threshold(self):
        W = cycle_channel(5)
        self.assertEqual(optimal_average_error(W, 2, 1), 0)
        self.assertEqual(optimal_average_error(W, 3, 1), F(1, 6))
        self.assertEqual(optimal_average_error(W, 5, 2), 0)
        self.assertGreater(optimal_average_error(W, 6, 2), 0)

    def test_feedback_helps_some(self):
        self.assertLess(optimal_average_error(z_channel(F(1, 5)), 4, 3),
                        no_feedback_errors(z_channel(F(1, 5)), 4, 3)[0])
        self.assertLess(optimal_average_error(bec(F(3, 10)), 4, 4),
                        no_feedback_errors(bec(F(3, 10)), 4, 4)[0])
        # BSC small cases: feedback does not help
        self.assertEqual(optimal_average_error(bsc(F(1, 10)), 4, 3),
                         no_feedback_errors(bsc(F(1, 10)), 4, 3)[0])

    def test_monotonicity(self):
        W = bsc(F(1, 10))
        vals = [optimal_average_error(W, M, 3) for M in range(2, 7)]
        self.assertTrue(all(vals[i] <= vals[i + 1] for i in range(4)))
        vals_n = [optimal_average_error(W, 4, n) for n in (1, 2, 3, 4)]
        self.assertTrue(all(vals_n[i] >= vals_n[i + 1] for i in range(3)))


class TestFiveCycleStrategies(unittest.TestCase):
    def test_peel_zero_at_A(self):
        A = five_cycle_A(10)
        for n in range(1, 9):
            self.assertEqual(five_cycle_strategy_error(A[n], n, "peel"), 0)

    def test_peel_prescribed_bounds(self):
        for n in range(5, 11):
            M = prescribed_count(F(5, 2), n)
            P = five_cycle_strategy_error(M, n, "peel")
            self.assertGreaterEqual(P, F(1, 20) * F(1, 32) ** n)
            self.assertLessEqual(P, F(32) ** (4 - n))
            # asymptotically exactly 4x the paper lower bound
            self.assertAlmostEqual(float(P / (F(1, 20) * F(1, 32) ** n)),
                                   4.0, delta=0.1)

    def test_peel_exponent(self):
        exps = []
        for n in (6, 8, 10, 12):
            P = five_cycle_strategy_error(prescribed_count(F(5, 2), n), n,
                                          "peel")
            exps.append(-math.log(float(P)) / n)
        self.assertTrue(all(exps[i] > exps[i + 1] for i in range(3)))
        self.assertGreater(exps[-1], math.log(32))

    def test_copy_prob_exponent(self):
        for cp in (F(1, 4), F(1, 128)):
            P = five_cycle_strategy_error(prescribed_count(F(5, 2), 10), 10,
                                          "peel", copy_prob=cp)
            exp = -math.log(float(P)) / 10
            self.assertGreater(exp, math.log(float(1 / cp)))
            self.assertLess(exp, math.log(float(1 / cp)) + 0.25)

    def test_policies_ordering(self):
        n = 8
        M = 2 * prescribed_count(F(5, 2), n)
        peel = five_cycle_strategy_error(M, n, "peel")
        split = five_cycle_strategy_error(M, n, "split", orig_frac=F(7, 10))
        orig = five_cycle_strategy_error(M, n, "orig")
        self.assertLess(split, peel)
        self.assertLess(split, orig)

    def test_allocation_tradeoff(self):
        t = allocation_tradeoff(F(2, 5))
        self.assertEqual(t["jump_multiplier"], 1)
        self.assertAlmostEqual(t["cost_rate"], 0.4 * math.log(32))
        # split allocation mean cost equals uniform p=2/5 cost
        split_mean = F(3, 5) * 0 + F(2, 5) * 1  # in units of log 32
        self.assertAlmostEqual(float(split_mean) * math.log(32),
                               t["cost_rate"])


class TestMisc(unittest.TestCase):
    def test_prescribed_count(self):
        self.assertEqual([prescribed_count(F(5, 2), n) for n in range(1, 7)],
                         [3, 7, 16, 40, 98, 245])
        self.assertEqual(prescribed_count(F(3), 4), 81)

    def test_list_simulation_sane(self):
        sim = list_miss_simulation(bsc(F(1, 10)), 16, 10, 2, 2000, seed=3)
        self.assertGreaterEqual(sim, 0)
        self.assertLess(sim, 0.5)

    def test_channel_validation(self):
        with self.assertRaises(ValueError):
            channel([[F(1, 2), F(1, 3)]])


if __name__ == "__main__":
    unittest.main()
