"""Comparative statics in COSTS over the prior simplex: k1, k2 (interventions) and kappa_I (tests).

Question: are experiments and interventions substitutes or complements?  Costs are the
right margin because, unlike budgets, they shift the price of one activity at a time.

Design
------
* k1 (cost of intervening on X1): 0.00 ... 0.90, at k2 = 0.90
* k2 (cost of intervening on X2): 0.30 ... 1.50, at k1 = 0.40
* every pair above is crossed with kappa_I (cost of one unit of test) = 0.02 ... 0.20
* benchmark: k1 = 0.40, k2 = 0.90, kappa_I = 0.05; everything else as in the main analysis
* both budgets are lifted and the menu is held at the 127 benchmark allocations.  With
  omega_p = 1.3 any increase in k1 or k2 would make "both" unaffordable, and the budget
  rather than the price would drive the response.

Usage
-----
    python run_cost_comparative_statics.py                  # solve, validate, tables, figures
    python run_cost_comparative_statics.py --figures-only   # redraw figures from the saved tables
    python run_cost_comparative_statics.py --jobs 1         # single process

Deterministic; the few sampled priors of the brute-force check use a fixed seed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from causal_experimentation.calibration import Calibration
from causal_experimentation.cost_sweep import CostSolution, solve_costs
from causal_experimentation.experiments import ExperimentCache
from causal_experimentation.models import ModelSpace, build_primitives
from causal_experimentation.observational import build_observational_technology
from causal_experimentation.priors import generate_prior_grid
from causal_experimentation.solver import AllocationEvaluator
from causal_experimentation.validation import Validator, direct_evaluate_allocation

ROOT = Path(__file__).resolve().parent
BENCHMARK = ROOT / "results"
RESULTS = ROOT / "results" / "cost_comparative_statics"
FIGURES = ROOT / "figures" / "cost_comparative_statics"


def cents(lo: int, hi: int, step: int) -> list[str]:
    return [f"{x / 100:.2f}" for x in range(lo, hi + 1, step)]


K1, K2, KAPPA = cents(0, 90, 5), cents(30, 150, 5), cents(2, 20, 1)
BENCH = {"k1": "0.40", "k2": "0.90", "kappa_I": "0.05"}
PAIRS = list(dict.fromkeys([(a, BENCH["k2"]) for a in K1] + [(BENCH["k1"], b) for b in K2]))
# Cost levels compared in the figures (each includes the benchmark)
LEVELS = {"k1": ["0.20", "0.30", "0.40", "0.50"], "k2": ["0.60", "0.90", "1.20", "1.40"],
          "kappa_I": ["0.02", "0.05", "0.08", "0.11"]}
# Cost increases used for the cross effects: (cost, from, to)
INCREASES = {"k1": ("0.20", "0.50"), "k2": ("0.60", "1.20"), "kappa_I": ("0.02", "0.11")}
STRATEGIES = ["no_investment", "invest_no_policy", "invest_policy1", "invest_policy2", "invest_both_policies"]


def setup():
    cal = Calibration()
    space = ModelSpace(cal)
    prims = build_primitives(cal, space, exact=True)
    obs = build_observational_technology(cal, space, prims)
    return cal, space, prims, obs, ExperimentCache(cal, space, obs), generate_prior_grid(cal, space)


def solve_part(ids) -> CostSolution:
    cal, space, prims, obs, cache, grid = setup()
    evaluator = AllocationEvaluator(cal, space, prims, cache, Validator())
    return solve_costs([grid[i] for i in ids], cal, space, prims, cache, evaluator, PAIRS, KAPPA)


def solve(jobs: int, n_priors: int) -> CostSolution:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"                                     # inherited by the worker processes
    parts = np.array_split(np.arange(n_priors), jobs)
    if jobs == 1:
        done = [solve_part(parts[0])]
    else:
        with ProcessPoolExecutor(jobs) as pool:
            done = list(pool.map(solve_part, parts))
    fields = ("allocation", "value", "baseline_value", "baseline_strategy", "p_strategy")
    joined = {f: np.concatenate([getattr(d, f) for d in done]) for f in fields}
    return CostSolution(**joined, near_ties=sum(d.near_ties for d in done), gross=np.concatenate([d.gross for d in done]))


# ---------------------------------------------------------------------- tables
def outcomes(sol: CostSolution, cache) -> dict:
    """Arrays [prior, pair, kappa_I] of every reported outcome at the optimum."""
    n = cache.alloc_array[sol.allocation]
    p = sol.p_strategy
    k1, k2 = (np.array([float(q[i]) for q in PAIRS])[None, :, None] for i in (0, 1))
    x1, x2 = p[..., 2] + p[..., 4], p[..., 3] + p[..., 4]
    base = sol.baseline_strategy[:, :, None]
    base_cost = k1 * np.isin(base, (2, 4)) + k2 * np.isin(base, (3, 4))
    return {"total_interventional_scale": n[..., 1:].sum(axis=-1), "n_o": n[..., 0],
            "optimal_value": sol.value, "baseline_value": np.broadcast_to(sol.baseline_value[:, :, None], sol.value.shape),
            "net_value_of_experimentation": sol.value - sol.baseline_value[:, :, None],
            **{f"probability_{s}": p[..., k] for k, s in enumerate(STRATEGIES)},
            "probability_investment": p[..., 1:].sum(axis=-1),
            "probability_intervene_X1": x1, "probability_intervene_X2": x2,
            "expected_intervention_cost": k1 * x1 + k2 * x2,
            "baseline_intervention_cost": np.broadcast_to(base_cost, sol.value.shape)}


def solution_table(sol, out, grid, cache) -> pd.DataFrame:
    """Prior-level optimum for every one-at-a-time cost and for the k1 x kappa_I levels of the figures."""
    j0, bench = KAPPA.index(BENCH["kappa_I"]), PAIRS.index((BENCH["k1"], BENCH["k2"]))
    cells = {(c, j0) for c in range(len(PAIRS))} | {(bench, j) for j in range(len(KAPPA))}
    cells |= {(PAIRS.index((a, BENCH["k2"])), KAPPA.index(b)) for a in LEVELS["k1"] for b in LEVELS["kappa_I"]}
    w = np.stack([p.w for p in grid])
    frames = []
    for c, j in sorted(cells):
        n = cache.alloc_array[sol.allocation[:, c, j]]
        df = pd.DataFrame({"k1": float(PAIRS[c][0]), "k2": float(PAIRS[c][1]), "kappa_I": float(KAPPA[j]),
                           "prior_id": [p.prior_id for p in grid], "w1": w[:, 0], "w2": w[:, 1], "w3": w[:, 2],
                           "allocation_id": sol.allocation[:, c, j], "n_12": n[:, 1], "n_21": n[:, 2], "n_1D": n[:, 3],
                           "n_2D": n[:, 4], "baseline_optimal_strategy": sol.baseline_strategy[:, c]})
        for name, x in out.items():
            df[name] = x[:, c, j]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def summary_table(sol, out) -> pd.DataFrame:
    """Averages for EVERY cost vector, over all priors and by benchmark strategy before experimenting."""
    base = sol.baseline_strategy[:, PAIRS.index((BENCH["k1"], BENCH["k2"]))]
    groups = {"all": np.ones(len(base), bool), **{f"benchmark_strategy_{s}": base == s for s in sorted(set(base))}}
    rows = []
    for g, mask in groups.items():
        for c, (k1, k2) in enumerate(PAIRS):
            for j, kappa in enumerate(KAPPA):
                row = {"group": g, "number_of_priors": int(mask.sum()), "k1": k1, "k2": k2, "kappa_I": kappa,
                       "priors_with_tests": int((out["total_interventional_scale"][mask, c, j] > 0).sum())}
                row.update({f"mean_{k}": v[mask, c, j].mean() for k, v in out.items()})
                rows.append(row)
    return pd.DataFrame(rows)


def cross_table(out, grid) -> pd.DataFrame:
    """Per prior: response of one activity to a higher price of the other (positive = substitutes)."""
    df = pd.DataFrame({"prior_id": [p.prior_id for p in grid], **{f"w{i + 1}": [p.w[i] for p in grid] for i in range(3)}})
    j0, bench = KAPPA.index(BENCH["kappa_I"]), PAIRS.index((BENCH["k1"], BENCH["k2"]))
    for cost in ("k1", "k2"):
        lo, hi = (PAIRS.index((x, BENCH["k2"]) if cost == "k1" else (BENCH["k1"], x)) for x in INCREASES[cost])
        for name, label in (("total_interventional_scale", "tests"), ("net_value_of_experimentation", "value_of_experimentation")):
            df[f"d_{label}_when_{cost}_rises"] = out[name][:, hi, j0] - out[name][:, lo, j0]
    lo, hi = (KAPPA.index(x) for x in INCREASES["kappa_I"])
    for name in ("probability_intervene_X1", "probability_intervene_X2", "expected_intervention_cost"):
        df[f"d_{name}_when_kappa_I_rises"] = out[name][:, bench, hi] - out[name][:, bench, lo]
    return df


# ------------------------------------------------------------------ validation
def validate(V, sol, out, grid, cal, space, obs, cache):
    j0, bench = KAPPA.index(BENCH["kappa_I"]), PAIRS.index((BENCH["k1"], BENCH["k2"]))
    S = "REPRODUCTION OF EARLIER RESULTS (full solver)"
    top = PAIRS.index(("0.80", BENCH["k2"]))
    cols = [f"probability_{s}" for s in STRATEGIES]
    for name, folder, c in (("benchmark", BENCHMARK, bench),
                            ("k1 = 0.80 equals the intervention budget 0.90 ('both' never worth it)",
                             BENCHMARK / "intervention_budget" / "budget_090", top)):
        vals = pd.read_csv(folder / "allocation_values.csv", float_precision="round_trip")
        dev = np.abs(vals["gross_expected_value"].to_numpy().reshape(len(grid), -1) - sol.gross[:, c]).max()
        V.check(S, f"{name}: gross value of every allocation at every prior", dev < 1e-12, f"max deviation {dev:.1e}")
        opt = pd.read_csv(folder / "optimal_allocations.csv", float_precision="round_trip")
        opt = opt[opt["experiment_budget"] == opt["experiment_budget"].max()].sort_values("prior_id")
        V.check(S, f"{name}: optimal allocation and strategy before experimenting",
                (opt["allocation_id"].to_numpy() == sol.allocation[:, c, j0]).all()
                and (opt["baseline_optimal_strategy"].to_numpy() == sol.baseline_strategy[:, c]).all(), f"{len(opt)} priors")
        dev = max(np.abs(opt[x].to_numpy() - sol.p_strategy[:, c, j0, k]).max() for k, x in enumerate(cols) if x in opt)
        V.check(S, f"{name}: strategy probabilities at the optimum", dev < 1e-12, f"max deviation {dev:.1e}")

    S = "BRUTE-FORCE CROSS-CHECK (exact rational arithmetic, independent implementation)"
    rng = np.random.default_rng(20261223)
    small = [a for a in range(cache.n_alloc) if cache.n_rows[a] <= 16]
    for pair in [("0.00", "0.90"), ("0.20", "0.90"), ("0.50", "0.90"), ("0.40", "0.60"), ("0.40", "1.20"), ("0.40", "1.40")]:
        c = PAIRS.index(pair)
        other = Calibration.from_overrides({"k1": pair[0], "k2": pair[1]})
        prims = build_primitives(other, space, exact=True)
        pid = int(rng.integers(len(grid)))
        dev = max(abs(float(direct_evaluate_allocation(other, space, prims, obs, cache.rates, grid[pid].mu_exact,
                                                       cache.allocations[a], 0, True)["gross"]) - sol.gross[pid, c, a])
                  for a in small)
        V.check(S, f"k1 = {pair[0]}, k2 = {pair[1]}, prior {pid}: gross value of {len(small)} allocations", dev < 1e-12,
                f"max deviation {dev:.1e}")

    S = "PRICE THEORY (V* is convex in costs; minus its slope is the demand)"
    c1 = [PAIRS.index((a, BENCH["k2"])) for a in K1]
    c2 = [PAIRS.index((BENCH["k1"], b)) for b in K2]
    tests = out["total_interventional_scale"]
    demands = [("k1", "P(intervene on X1)", sol.value[:, c1], out["probability_intervene_X1"][:, c1], K1, 1),
               ("k2", "P(intervene on X2)", sol.value[:, c2], out["probability_intervene_X2"][:, c2], K2, 1),
               ("kappa_I", "number of tests", sol.value, tests, KAPPA, 2)]
    for cost, label, value, demand, levels, axis in demands:
        step = np.diff([float(x) for x in levels]).reshape((-1, 1) if axis == 1 else (1, -1))[None]
        fall = -np.diff(value, axis=axis)
        d_lo = np.take(demand, range(len(levels) - 1), axis=axis)
        d_hi = np.take(demand, range(1, len(levels)), axis=axis)
        eps = 10 * cal.tol
        V.check(S, f"{cost}: demand x step bounds the fall in V* on every interval, at every prior",
                (d_hi * step - eps <= fall).all() and (fall <= d_lo * step + eps).all(), f"{fall.size} intervals")
        V.check(S, f"{cost}: {label} never increases in its own cost", (d_hi <= d_lo + 1e-9).all())
    probs = sol.p_strategy.sum(axis=-1)
    V.check(S, "Strategy probabilities sum to 1", np.abs(probs - 1).max() < 1e-12)
    V.check(S, "Experimentation is never worth less than deciding immediately",
            (out["net_value_of_experimentation"] >= -cal.tol).all())


# ----------------------------------------------------------------- provenance
def sha256(path: Path) -> str:
    data = path.read_bytes()
    if path.suffix not in (".png", ".pdf"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def write_manifest() -> None:
    code = [Path(__file__).resolve(), *sorted((ROOT / "causal_experimentation").glob("*.py"))]
    record = lambda paths: {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}
    manifest = {
        "command": "python run_cost_comparative_statics.py",
        "costs": {"k1": K1, "k2": K2, "kappa_I": KAPPA, "benchmark": BENCH, "figure_levels": LEVELS, "increases": INCREASES},
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                        "matplotlib": matplotlib.__version__, "platform": platform.platform()},
        "sha256_note": "text files are hashed with LF line endings",
        "sha256_code": record(code),
        "sha256_results": record(sorted(p for p in RESULTS.glob("*") if p.name != "manifest.json")),
        "sha256_figures": record(sorted(p for p in FIGURES.rglob("*") if p.is_file()))}
    (RESULTS / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def draw(space, cal, cache) -> list[Path]:
    from causal_experimentation.figures_cost_sweep import make_figures
    read = lambda n: pd.read_csv(RESULTS / f"{n}.csv", float_precision="round_trip")
    return make_figures(read("optimal_solutions"), read("cross_cost_effects"), cache, space, cal, FIGURES,
                        {k: [float(x) for x in v] for k, v in LEVELS.items()}, {k: float(v) for k, v in BENCH.items()},
                        {k: tuple(float(x) for x in v) for k, v in INCREASES.items()})


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1), help="worker processes (default: up to 4)")
    p.add_argument("--figures-only", action="store_true", help="redraw the figures from the saved tables")
    args = p.parse_args(argv)
    t0 = time.perf_counter()
    cal, space, prims, obs, cache, grid = setup()
    if not args.figures_only:
        print(f"Solving {len(grid)} priors x {len(PAIRS)} intervention-cost pairs x {len(KAPPA)} test costs ...", flush=True)
        sol = solve(args.jobs, len(grid))
        out = outcomes(sol, cache)
        print(f"  solved in {time.perf_counter() - t0:.0f} s; validating and writing tables ...", flush=True)
        V = Validator()
        validate(V, sol, out, grid, cal, space, obs, cache)
        RESULTS.mkdir(parents=True, exist_ok=True)
        for name, df in (("optimal_solutions", solution_table(sol, out, grid, cache)),
                         ("cost_grid_summary", summary_table(sol, out)), ("cross_cost_effects", cross_table(out, grid))):
            df.to_csv(RESULTS / f"{name}.csv", index=False)
        header = ["COMPARATIVE STATICS IN COSTS (k1, k2, kappa_I) - VALIDATION REPORT", "",
                  f"Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__}, {platform.platform()}",
                  f"Cost vectors: {len(PAIRS) * len(KAPPA)}; priors: {len(grid)}; strategy near-ties resolved exactly: {sol.near_ties}"]
        text = V.report(header).split("\n" + "=" * 72 + "\nNUMERICAL ACCURACY")[0].rstrip()
        (RESULTS / "validation_report.txt").write_text(text + f"\n\n{V.summary()}\n", encoding="utf-8")
        print(f"Validation: {V.summary()}")
        for sec, name, ok, detail in V.failures:
            print(f"  FAILED [{sec}] {name} ({detail})")
        if V.failures:
            return 1
    print("Generating figures ...", flush=True)
    paths = draw(space, cal, cache)
    write_manifest()
    print(f"{len(paths)} figure files; {time.perf_counter() - t0:.0f} s in total")
    return 0


if __name__ == "__main__":
    sys.exit(main())
