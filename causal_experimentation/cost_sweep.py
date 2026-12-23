"""Optimal experimentation for many cost vectors (k1, k2, kappa_I) in ONE pass over the posteriors.

Costs are linear in the payoffs, so beliefs and consideration sets do not depend on them:

    value of policy p after signal y   =  b_p(y) - c_p,   b_p(y) = R E[pi_theta(p) | y, considered] - K
    gross value of allocation n        =  sum_y m(y) max{0, max_p b_p(y) - c_p}
    net value                          =  gross(n) - kappa_o n_o - kappa_I sum_ij n_ij

b_p(y) and m(y) are therefore computed once per prior and re-used for every cost vector.
Signals with the same likelihood (permutations of the observational draws, and outcomes z and 7 - z,
whose rows of L_O coincide exactly) are evaluated once and weighted by their number.  The menu of allocations is held fixed (the 127 benchmark allocations)
and both budgets are lifted, so that responses are price effects only.

Boundary posteriors (= d) and ties between strategies are resolved in exact rational arithmetic,
with the benchmark tie rules.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .calibration import to_fraction
from .exact import break_strategy_tie, evaluate_signal_exact

N_STRATEGIES = 5            # 0 none, 1 invest, 2 X1, 3 X2, 4 both (benchmark ids)


@dataclass
class SignalClasses:
    """Signals with distinct likelihoods: draws are exchangeable and some outcomes equivalent."""
    rows: np.ndarray          # representative row in cache.L
    weight: np.ndarray        # number of ordered signals in the class
    L: np.ndarray             # (classes, models) likelihood of ONE ordered signal
    starts: np.ndarray        # first class of every allocation

    @classmethod
    def build(cls, cache) -> "SignalClasses":
        # Outcomes with exactly the same likelihood under every model are interchangeable.
        lik = [tuple(row) for row in cache.obs.models_exact]
        first = [lik.index(row) for row in lik]                      # canonical outcome
        size = Counter(first)
        keep, weight = [], []
        for r in range(cache.L.shape[0]):
            seq = cache.row_sequence(r)
            if all(first[z] == z for z in seq) and all(a <= b for a, b in zip(seq, seq[1:])):
                keep.append(r)
                n = math.factorial(len(seq))
                for z, c in Counter(seq).items():
                    n = n // math.factorial(c) * size[z] ** c
                weight.append(n)
        rows = np.array(keep)
        if sum(weight) != cache.L.shape[0]:
            raise AssertionError("signal classes do not cover every ordered signal")
        alloc = cache.alloc_of_row[rows]
        starts = np.flatnonzero(np.r_[True, alloc[1:] != alloc[:-1]])
        if len(starts) != cache.n_alloc:
            raise AssertionError("an allocation has no signal class")
        return cls(rows, np.array(weight, dtype=float), cache.L[rows], starts)


@dataclass
class CostSolution:
    """Arrays indexed [prior, policy-cost pair, kappa_I]."""
    allocation: np.ndarray
    value: np.ndarray             # V*
    baseline_value: np.ndarray    # [prior, pair] value of deciding immediately
    baseline_strategy: np.ndarray  # [prior, pair]
    p_strategy: np.ndarray        # [prior, pair, kappa_I, strategy] at the optimal allocation
    near_ties: int
    gross: np.ndarray             # [prior, pair, allocation]


def policy_costs(k1, k2) -> list:
    return [k1 * 0, k1, k2, k1 + k2]


def solve_costs(priors, cal, space, prims, cache, evaluator, pairs, kappas, batch: int = 32) -> CostSolution:
    """pairs: list of (k1, k2) strings; kappas: list of kappa_I strings."""
    if [spec for _, spec in space.policies] != [{}, {"X1": 1}, {"X2": 1}, {"X1": 1, "X2": 1}]:
        raise ValueError("the benchmark policies are required")
    sc = SignalClasses.build(cache)
    PI = prims.array("PI")
    R, K, tol = cal.fl("R"), cal.fl("K"), cal.tol
    exact_costs = [policy_costs(to_fraction(a), to_fraction(b)) for a, b in pairs]
    float_costs = np.array([[float(c) for c in row] for row in exact_costs])
    n = cache.alloc_array
    n_int = n[:, 1:].sum(axis=1)
    kf = [to_fraction(k) for k in kappas]
    spend = [[cal.num("kappa_o") * int(o) + k * int(i) for o, i in zip(n[:, 0], n_int)] for k in kf]
    spend_float = np.array([[float(x) for x in row] for row in spend])
    # allocation ties: cheapest first, then lexicographic, as in the benchmark
    rank = np.empty((len(kf), cache.n_alloc), dtype=np.int64)
    for q, row in enumerate(spend):
        order = sorted(range(cache.n_alloc), key=lambda a: (row[a],) + cache.allocations[a])
        rank[q, order] = np.arange(cache.n_alloc)

    P, C, Q, A = len(priors), len(pairs), len(kappas), cache.n_alloc
    out = CostSolution(np.empty((P, C, Q), int), np.empty((P, C, Q)), np.empty((P, C)), np.empty((P, C), int),
                       np.empty((P, C, Q, N_STRATEGIES)), 0, np.empty((P, C, A)))
    zero = cache.zero_index
    tie_order = list(cal.strategy_tie_order)
    for p0 in range(0, P, batch):
        group = priors[p0:p0 + batch]
        B = len(group)
        W = sc.L[None] * np.stack([p.mu for p in group])[:, None, :]
        m = W.sum(axis=2)
        considered = evaluator.consideration(group, W, m, m > 0, 0, {}, record=False, rows=sc.rows)
        kept = np.where(considered, W, 0.0)
        benefit = R * (kept @ PI) / kept.sum(axis=2)[:, :, None] - K                    # (B, classes, 4)
        mass = m * sc.weight
        memo: dict = {}
        for c in range(C):
            values = np.concatenate([np.zeros((B, len(sc.rows), 1)), benefit - float_costs[c]], axis=2)
            choice = values.argmax(axis=2)
            top = np.take_along_axis(values, choice[:, :, None], axis=2)[:, :, 0]
            tied = ((values >= top[:, :, None] - cal.strategy_tie_band).sum(axis=2) > 1)
            for b, r in np.argwhere(tied):
                if (b, r) not in memo:
                    ex = evaluate_signal_exact(cache, group[b], int(sc.rows[r]), prims.U, cal.num("d"), tie_order)
                    memo[b, r] = [cal.num("R") * sum(w * prims.PI[t][p] for t, w in enumerate(ex.restricted) if w)
                                  - cal.num("K") for p in range(4)]
                vals = [Fraction(0)] + [x - k for x, k in zip(memo[b, r], exact_costs[c])]
                best = max(vals)
                choice[b, r] = break_strategy_tie([s for s, v in enumerate(vals) if v == best], tie_order)
                out.near_ties += 1
            gross = np.add.reduceat(mass * top, sc.starts, axis=1)
            prob = np.stack([np.add.reduceat(mass * (choice == s), sc.starts, axis=1)
                             for s in range(N_STRATEGIES)], axis=2)
            sl = slice(p0, p0 + B)
            out.gross[sl, c] = gross
            out.baseline_value[sl, c] = gross[:, zero]
            out.baseline_strategy[sl, c] = prob[:, zero].argmax(axis=1)
            for q in range(Q):
                net = gross - spend_float[q]
                best = net.max(axis=1)
                sel = np.where(net >= best[:, None] - tol, rank[q], A).argmin(axis=1)
                out.allocation[sl, c, q] = sel
                out.value[sl, c, q] = best
                out.p_strategy[sl, c, q] = prob[np.arange(B), sel]
    return out
