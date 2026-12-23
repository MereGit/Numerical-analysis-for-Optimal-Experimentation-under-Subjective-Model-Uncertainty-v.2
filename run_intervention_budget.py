"""Comparative statics in the INTERVENTION budget omega_p (0.9 versus 1.3), over the prior simplex.

The intervention budget caps the cost of the policy implemented when investing
(k1 = 0.4 for X1, k2 = 0.9 for X2; million euros).  A policy is available iff its
exact cost does not exceed omega_p:

    omega_p = 1.3   none, X1, X2, both      (benchmark, as in run_comparative_statics.py)
    omega_p = 0.9   none, X1, X2            ("both" costs 1.3 and is not affordable)

Everything else (priors, likelihoods, consideration threshold, experimentation
budgets 0.10 and 0.20, tie rules, solver) is the benchmark.  omega_p must not be
confused with the EXPERIMENTATION budget omega_E, which caps spending on experiments.

Usage
-----
    python run_intervention_budget.py                  # solve, validate, tables, figures
    python run_intervention_budget.py --figures-only   # redraw figures from the saved tables
    python run_intervention_budget.py --jobs 1         # solve the two budgets one after the other

Each budget is solved by run_comparative_statics.py in its own
process, with a calibration override derived here.  The omega_p = 1.3 run must
reproduce the benchmark tables already in results/ and is therefore not stored
again; the omega_p = 0.9 run is stored in results/intervention_budget/budget_090/.
The computation is deterministic (no Monte Carlo).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from causal_experimentation.calibration import Calibration, to_fraction
from causal_experimentation.experiments import ExperimentCache
from causal_experimentation.models import ModelSpace, build_primitives
from causal_experimentation.observational import build_observational_technology
from causal_experimentation.validation import Validator

INTERVENTION_BUDGETS = ("0.9", "1.3")
ROOT = Path(__file__).resolve().parent
BENCHMARK = ROOT / "results"
RESULTS = ROOT / "results" / "intervention_budget"
FIGURES = ROOT / "figures" / "intervention_budget"
TOL = 1e-10                       # as Calibration.tol
KEYS = ["intervention_budget", "experiment_budget"]
# Tables stacked over the two intervention budgets (first column: intervention_budget)
STACKED = ["optimal_allocations", "contingent_strategies", "uniform_benchmark", "allocation_summary",
           "allocation_type_summary", "theory_reconsideration_prior_level"]


def folder(omega: str) -> str:
    """'budget_090' for 0.9, 'budget_130' for 1.3 (same labels as the experimentation budgets)."""
    return f"budget_{Calibration.budget_label(omega)}"


def overrides_for(omega: str) -> dict:
    """Calibration override: keep exactly the policies whose cost is <= omega (exact arithmetic)."""
    cal = Calibration()
    cost = cal.intervention_costs(exact=True)
    names = list(cal.policies)
    kept = [n for n in names if sum(cost[v] for v in cal.policies[n]) <= to_fraction(omega)]
    if kept != names[:len(kept)]:
        raise ValueError("dropping these policies would renumber the strategies; ids must stay comparable")
    return {"omega_p": omega, "policies": {n: cal.policies[n] for n in kept},
            "strategy_tie_order": [s for s in cal.strategy_tie_order if s <= len(kept)]}


# ---------------------------------------------------------------------- solving
def solve(omega: str, work: Path, threads: int) -> Path:
    out = work / folder(omega)
    out.mkdir(parents=True)
    calibration = out / "calibration_overrides.json"
    calibration.write_text(json.dumps(overrides_for(omega), indent=2) + "\n", encoding="utf-8")
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[var] = str(threads)
    print(f"  omega_p = {omega}: solving ...", flush=True)
    t = time.perf_counter()
    run = subprocess.run([sys.executable, str(ROOT / "run_comparative_statics.py"), "--calibration",
                          str(calibration), "--results-dir", str(out), "--no-figures"],
                         cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8")
    if run.returncode != 0:
        raise RuntimeError(f"omega_p = {omega} failed:\n{run.stdout[-3000:]}\n{run.stderr[-3000:]}")
    line = next(x for x in run.stdout.splitlines() if x.startswith("Validation:"))
    print(f"  omega_p = {omega}: {line} ({time.perf_counter() - t:.0f} s)", flush=True)
    return out


def table_deviation(a: Path, b: Path) -> float:
    """Largest absolute numeric deviation between two CSV files; inf if anything else differs."""
    if a.read_bytes().replace(b"\r\n", b"\n") == b.read_bytes().replace(b"\r\n", b"\n"):
        return 0.0
    x, y = pd.read_csv(a, float_precision="round_trip", low_memory=False), pd.read_csv(b, float_precision="round_trip", low_memory=False)
    if list(x.columns) != list(y.columns) or len(x) != len(y):
        return float("inf")
    worst = 0.0
    for c in x.columns:
        if pd.api.types.is_float_dtype(x[c]) and pd.api.types.is_float_dtype(y[c]):
            u, v = x[c].to_numpy(), y[c].to_numpy()
            if (np.isnan(u) != np.isnan(v)).any():
                return float("inf")
            if (~np.isnan(u)).any():
                worst = max(worst, float(np.nanmax(np.abs(u - v))))
        elif not x[c].astype(str).equals(y[c].astype(str)):
            return float("inf")
    return worst


# ----------------------------------------------------------------- comparison
def stack(runs: dict, name: str) -> pd.DataFrame:
    parts = []
    for omega, path in runs.items():
        df = pd.read_csv(path / f"{name}.csv", float_precision="round_trip", low_memory=False)
        df.insert(0, "intervention_budget", float(omega))
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    if "probability_invest_both_policies" in out:        # policy not available, hence never chosen
        out["probability_invest_both_policies"] = out["probability_invest_both_policies"].fillna(0.0)
    return out


def baseline_table(runs: dict) -> pd.DataFrame:
    """Optimal strategy without experimentation, per prior and intervention budget."""
    parts = []
    for omega, path in runs.items():
        df = pd.read_csv(path / "prior_grid.csv", float_precision="round_trip")
        values = [c for c in df.columns if c.startswith("baseline_value_")]
        df = df[["prior_id", "j1", "j2", "j3", "w1", "w2", "w3", *values, "baseline_optimal_strategy"]]
        df.insert(0, "intervention_budget", float(omega))
        parts.append(df)
    return pd.concat(parts, ignore_index=True)          # NaN value = strategy not affordable


def difference_table(opt: pd.DataFrame, cont: pd.DataFrame) -> pd.DataFrame:
    """Per prior and experimentation budget: high minus low intervention budget."""
    lo, hi = (float(o) for o in INTERVENTION_BUDGETS)
    key = ["experiment_budget", "prior_id"]
    a, b = (opt[opt["intervention_budget"] == o].sort_values(key).reset_index(drop=True) for o in (lo, hi))
    if not a[key].equals(b[key]):
        raise AssertionError("tables are not aligned by prior and experimentation budget")
    out = a[["prior_id", "w1", "w2", "w3", "experiment_budget"]].copy()
    tag = {lo: Calibration.budget_label(INTERVENTION_BUDGETS[0]), hi: Calibration.budget_label(INTERVENTION_BUDGETS[1])}
    for o, df in ((lo, a), (hi, b)):
        out[f"allocation_id_{tag[o]}"] = df["allocation_id"]
        out[f"baseline_strategy_{tag[o]}"] = df["baseline_optimal_strategy"]
    grid = cont[cont["prior_id"].astype(str) != "uniform"].copy()
    grid["prior_id"] = grid["prior_id"].astype(int)
    ca, cb = (grid[grid["intervention_budget"] == o].sort_values(key).reset_index(drop=True) for o in (lo, hi))
    rel = ["n_12", "n_21", "n_1D", "n_2D"]
    out["allocation_changes"] = a["allocation_id"] != b["allocation_id"]
    out["baseline_strategy_changes"] = a["baseline_optimal_strategy"] != b["baseline_optimal_strategy"]
    plan = ["allocation_id", "baseline_strategy", "strategy_after_y1", "strategy_after_y0"]
    out["any_choice_changes"] = (ca[plan].fillna(-1).to_numpy() != cb[plan].fillna(-1).to_numpy()).any(axis=1)
    out["diff_n_o"] = b["n_o"] - a["n_o"]
    out["diff_total_interventional_scale"] = b[rel].sum(axis=1) - a[rel].sum(axis=1)
    for c in ("optimal_value", "baseline_value", "net_value_of_experimentation", "total_expenditure",
              "probability_reconsideration", "probability_investment", "probability_strategy_change",
              "probability_invest_policy1", "probability_invest_policy2", "probability_invest_both_policies"):
        out[f"diff_{c}"] = b[c] - a[c]
    return out


def validate(V: Validator, runs: dict, tables: dict):
    lo, hi = INTERVENTION_BUDGETS
    S = "POLICY SETS"
    cal = Calibration()
    cost = cal.intervention_costs(exact=True)
    for omega in runs:
        used = overrides_for(omega)["policies"]
        direct = {n for n, spec in cal.policies.items() if sum(cost[v] for v in spec) <= to_fraction(omega)}
        V.check(S, f"omega_p = {omega}: policy set is exactly the affordable one", set(used) == direct,
                ", ".join(f"{n} (cost {float(sum(cost[v] for v in cal.policies[n])):g})" for n in used))
        report = (runs[omega] / "validation_report.txt").read_text(encoding="utf-8")
        V.check(S, f"omega_p = {omega}: every check of the main pipeline passes, incl. brute-force cross-check",
                "  PASS  " in report and "  FAIL  " not in report and "[SOLVER CROSS-CHECK]" in report,
                f"{report.count('  PASS  ')} checks")

    S = "REPRODUCTION OF THE BENCHMARK"
    names = sorted(p.name for p in BENCHMARK.glob("*.csv"))
    for name in names:
        dev = table_deviation(runs[hi] / name, BENCHMARK / name)
        V.check(S, f"omega_p = {hi} reproduces results/{name}", dev <= 1e-12, f"max deviation {dev:.1e}")
    rel_paths = sorted(p.relative_to(BENCHMARK / "likelihoods") for p in (BENCHMARK / "likelihoods").rglob("*.csv"))
    for omega, path in runs.items():
        dev = max(table_deviation(path / "likelihoods" / p, BENCHMARK / "likelihoods" / p) for p in rel_paths)
        V.check(S, f"omega_p = {omega}: all likelihood matrices equal those in results/likelihoods", dev <= 1e-15,
                f"{len(rel_paths)} files, max deviation {dev:.1e}")

    dev = table_deviation(runs[lo] / "observational_learning.csv", BENCHMARK / "observational_learning.csv")
    V.check(S, f"omega_p = {lo}: observational-learning diagnostics equal results/observational_learning.csv",
            dev <= 1e-12, f"max deviation {dev:.1e}")

    S = "COMPARATIVE STATICS"
    values = {o: pd.read_csv(runs[o] / "allocation_values.csv", float_precision="round_trip") for o in runs}
    same_rows = values[lo][["prior_id", "allocation_id"]].equals(values[hi][["prior_id", "allocation_id"]])
    gain = values[hi]["gross_expected_value"] - values[lo]["gross_expected_value"]
    V.check(S, "Value of EVERY allocation at every prior is weakly higher with the larger intervention budget",
            same_rows and gain.min() >= -TOL, f"{len(gain)} prior-allocation pairs, min difference {gain.min():.1e}")
    diff = tables["budget_differences"]
    V.check(S, "Optimal value is weakly increasing in the intervention budget",
            diff["diff_optimal_value"].min() >= -TOL, f"min {diff['diff_optimal_value'].min():.1e}")
    unused = diff["diff_optimal_value"].abs() <= TOL
    V.check(S, "Where 'both' is chosen with positive probability at the optimum under 1.3, the value strictly rises",
            (~unused[diff["diff_probability_invest_both_policies"] > 0]).all(),
            f"{int((diff['diff_probability_invest_both_policies'] > 0).sum())} prior-budget pairs")
    base = tables["baseline_strategies"]
    b_lo = base[base["intervention_budget"] == float(lo)].reset_index(drop=True)
    b_hi = base[base["intervention_budget"] == float(hi)].reset_index(drop=True)
    cols = [c for c in b_lo.columns if c.startswith("baseline_value_") and b_lo[c].notna().all()]
    V.check(S, "No-experiment values of the common strategies do not depend on the intervention budget",
            np.array_equal(b_lo[cols].to_numpy(), b_hi[cols].to_numpy()), f"{len(cols)} strategies")
    keep = b_hi["baseline_optimal_strategy"] < len(cols)
    V.check(S, "Affordable benchmark baseline choices are unchanged when 'both' is removed",
            (b_lo.loc[keep, "baseline_optimal_strategy"] == b_hi.loc[keep, "baseline_optimal_strategy"]).all(),
            f"{int(keep.sum())} priors")
    opt = tables["optimal_allocations"]
    V.check(S, "'Both' is never chosen under the smaller budget",
            (opt.loc[opt["intervention_budget"] == float(lo), "probability_invest_both_policies"] == 0).all())
    n = len(b_lo)
    V.check(S, f"optimal_allocations.csv: one row per prior x intervention budget x experimentation budget",
            len(opt) == 4 * n and not opt.duplicated(["prior_id", *KEYS]).any(), f"{len(opt)} rows")


# ----------------------------------------------------------------- provenance
def sha256(path: Path) -> str:
    """Checksum with normalised line endings for text, so it does not depend on git's autocrlf."""
    data = path.read_bytes()
    if path.suffix not in (".png", ".pdf", ".xlsx"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def write_manifest() -> None:
    code = [ROOT / "run_comparative_statics.py", Path(__file__).resolve(),
            *sorted((ROOT / "causal_experimentation").glob("*.py"))]
    tables = sorted(p for p in RESULTS.rglob("*") if p.is_file() and p.name != "manifest.json")
    figures = sorted(p for p in FIGURES.glob("*") if p.is_file())
    record = lambda paths: {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}
    manifest = {
        "command": "python run_intervention_budget.py",
        "intervention_budgets": list(INTERVENTION_BUDGETS),
        "calibration_overrides": {o: overrides_for(o) for o in INTERVENTION_BUDGETS},
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                        "matplotlib": matplotlib.__version__, "platform": platform.platform()},
        "random_seed": "none needed: results are deterministic (the cross-check sample uses a fixed seed)",
        "sha256_note": ("text files are hashed with LF line endings; validation reports contain run times "
                        "and therefore change between runs"),
        "sha256_code": record(code), "sha256_results": record(tables), "sha256_figures": record(figures)}
    (RESULTS / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def draw() -> list[Path]:
    from causal_experimentation.figures_intervention_budget import make_figures
    cal = Calibration()
    space = ModelSpace(cal)
    obs = build_observational_technology(cal, space, build_primitives(cal, space, exact=True))
    cache = ExperimentCache(cal, space, obs)
    names = [*STACKED, "baseline_strategies", "budget_differences"]
    tables = {n: pd.read_csv(RESULTS / f"{n}.csv", float_precision="round_trip", low_memory=False) for n in names}
    return make_figures(tables, cache, space, cal, FIGURES)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jobs", type=int, default=2, choices=(1, 2), help="budgets solved at the same time (default 2)")
    p.add_argument("--figures-only", action="store_true", help="redraw the figures from the saved tables")
    args = p.parse_args(argv)
    t0 = time.perf_counter()
    if args.figures_only:
        paths = draw()
        write_manifest()
        print(f"Redrew {len(paths)} figure files in {time.perf_counter() - t0:.0f} s")
        return 0

    V = Validator()
    with tempfile.TemporaryDirectory(prefix="intervention_budget_") as tmp:
        print("Solving the prior grid for every intervention budget ...", flush=True)
        threads = max(1, (os.cpu_count() or 2) // args.jobs)
        with ThreadPoolExecutor(args.jobs) as pool:
            done = list(pool.map(lambda o: solve(o, Path(tmp), threads), INTERVENTION_BUDGETS))
        runs = dict(zip(INTERVENTION_BUDGETS, done))

        print("Building the comparison tables and validating ...", flush=True)
        tables = {name: stack(runs, name) for name in STACKED}
        tables["baseline_strategies"] = baseline_table(runs)
        tables["budget_differences"] = difference_table(tables["optimal_allocations"], tables["contingent_strategies"])
        validate(V, runs, tables)

        RESULTS.mkdir(parents=True, exist_ok=True)
        for name, df in tables.items():
            df.to_csv(RESULTS / f"{name}.csv", index=False)
        low = INTERVENTION_BUDGETS[0]
        # Likelihoods and learning diagnostics do not depend on omega_p (both checked in validate): not duplicated.
        shutil.copytree(runs[low], RESULTS / folder(low), dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("likelihoods", "observational_learning.csv"))

    print("Generating figures ...", flush=True)
    paths = draw()
    V.check("FIGURES", "All figures written and non-empty", all(f.stat().st_size > 0 for f in paths),
            f"{len(paths)} files")
    header = ["COMPARATIVE STATICS IN THE INTERVENTION BUDGET omega_p - VALIDATION REPORT",
              f"omega_p in {{{', '.join(INTERVENTION_BUDGETS)}}}; details of the 0.9 run: budget_090/validation_report.txt", "",
              f"Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__}, "
              f"Matplotlib {matplotlib.__version__}, {platform.platform()}"]
    text = V.report(header).split("\n" + "=" * 72 + "\nNUMERICAL ACCURACY")[0].rstrip()
    (RESULTS / "validation_report.txt").write_text(text + f"\n\n{V.summary()}\n", encoding="utf-8")
    write_manifest()
    print(f"Validation: {V.summary()} ({time.perf_counter() - t0:.0f} s in total)")
    for sec, name, ok, detail in V.failures:
        print(f"  FAILED [{sec}] {name} ({detail})")
    return 0 if not V.failures else 1


if __name__ == "__main__":
    sys.exit(main())
