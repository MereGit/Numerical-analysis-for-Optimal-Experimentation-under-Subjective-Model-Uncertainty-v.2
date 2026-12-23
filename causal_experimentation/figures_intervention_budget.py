"""Figures comparing two INTERVENTION budgets omega_p (see run_intervention_budget.py).

Same palette, layout, scales, strategy ids and file names as figures.py, whose
functions are reused unchanged whenever their text does not refer to the
experimentation budget omega_E.  Colours keep their benchmark meaning: an
allocation or strategy has the same colour here and in figures/.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import figures as fg
from . import ternary as tx
from .figures import fs


class InterventionBudgetContext(fg.FigureContext):
    """FigureContext whose compared 'budgets' are values of omega_p.

    The parent class groups tables by ``experiment_budget``; here that column
    carries omega_p, for the single (common) solution at both omega_E.
    """

    def __init__(self, tables, cache, space, cal, out: Path, omega_e: list):
        super().__init__(tables, cache, space, cal, out)
        self.omega_e = omega_e

    @staticmethod
    def budget_label(b) -> str:
        return rf"Budget $\omega_p$ = {b:.2f}"

    def save(self, fig, stem: str):
        """As the parent, but without a creation date, so reruns give byte-identical PDFs."""
        for ext, kw in (("png", {"dpi": 300}), ("pdf", {"metadata": {"CreationDate": None}})):
            path = self.out / f"{stem}.{ext}"
            fig.savefig(path, **kw)
            self.paths.append(path)
        plt.close(fig)

    def note(self, fig, extra: str = "", y_in: float = 0.06):
        own = (r"$\omega_p$: intervention budget. Identical for $\omega_E$ = "
               + ", ".join(f"{b:.2f}" for b in self.omega_e) + ".")
        super().note(fig, (extra + " " + own).strip(), y_in)


def relabel(df: pd.DataFrame) -> pd.DataFrame:
    """One solution per prior and omega_p, with omega_p in the column the figure code groups by.

    Raises if any plotted quantity differs between the experimentation budgets.
    """
    skip = {"experiment_budget", "budget_utilization", "optimality_gap"}
    cols = [c for c in df.columns if c not in skip]
    groups = [g[cols].reset_index(drop=True) for _, g in df.groupby("experiment_budget", sort=True)]
    for g in groups[1:]:
        pd.testing.assert_frame_equal(groups[0], g, check_exact=True)
    return groups[-1].rename(columns={"intervention_budget": "experiment_budget"})


# ---------------------------------------------------------------- figures with their own text
def allocation_colors(c) -> dict:
    """Benchmark colours for benchmark allocations; further allocations take the next slots."""
    zero = c.cache.zero_index
    bench = sorted(set(c.by_budget[c.budgets[-1]]["allocation_id"]) - {zero})
    extra = sorted(set(c.opt["allocation_id"]) - {zero} - set(bench))
    if len(bench + extra) > len(fg.CATEGORICAL):
        raise ValueError("more distinct allocations than colours")
    return {zero: fg.NEUTRAL, **{a: fg.CATEGORICAL[k] for k, a in enumerate(bench + extra)}}


def fig_optimal_allocation(c):
    color = allocation_colors(c)
    lay = fg.Layout(1, len(c.budgets), panel=3.4, top=0.55, bottom=0.75 + 0.2 * (len(color) + 2), hgap=0.15)
    for ax, b in zip(lay.axes[0], c.budgets):
        df = c.by_budget[b]
        c.panel(ax, df, colors=[color[a] for a in df["allocation_id"]])
        ax.set_title(c.budget_label(b), pad=1)
    counts = {b: c.by_budget[b]["allocation_id"].value_counts() for b in c.budgets}
    handles, labels = [], []
    for a, col in color.items():
        vec = "(" + ", ".join(str(int(x)) for x in c.cache.alloc_array[a]) + ")"
        cnt = " | ".join(str(int(counts[b].get(a, 0))) for b in c.budgets)
        handles.append(Patch(facecolor=col, edgecolor="none"))
        labels.append(f"{vec}   {c.allocation_description(a)}   [{cnt}]")
    handles.append(Line2D([], [], marker="o", ls="", mfc="white", mec=tx.INK, ms=5))
    labels.append("uniform prior (1/3, 1/3, 1/3)")
    lay.fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, (lay.bottom - 0.08) / lay.H),
                   fontsize=fs(7.5), frameon=False, handlelength=1.4, alignment="left", title_fontsize=fs(8),
                   title=r"Optimal allocation $(n_o, n_{12}, n_{21}, n_{1D}, n_{2D})$   "
                         "[grid points at budget " + " | ".join(f"{b:.2f}" for b in c.budgets) + "]")
    lay.title("Optimal experimental allocation over the prior simplex")
    c.note(lay.fig)
    c.save(lay.fig, "optimal_allocation")


def fig_value(c):
    norm = fg._value_norm(c)
    lay = fg.Layout(1, len(c.budgets), panel=3.4, top=0.55, bottom=1.2, hgap=0.15)
    for ax, b in zip(lay.axes[0], c.budgets):
        df = c.by_budget[b]
        coll = c.panel(ax, df, values=df["net_value_of_experimentation"], cmap=fg.SEQUENTIAL, norm=norm)
        ax.set_title(c.budget_label(b), pad=1)
    fg._colorbar(lay.fig, coll, lay.cax(y=0.76, shrink=0.15),
                 r"$V^*(\mu,\omega_p) - V_0(\mu,\omega_p)$, million euros (shared scale)")
    lay.title("Net value of optimal experimentation relative to immediate decision")
    c.note(lay.fig, extra=r"$V_0$ = value of deciding immediately under the same $\omega_p$.")
    c.save(lay.fig, "experimentation_value")


def fig_baseline(c, base: pd.DataFrame):
    lay = fg.Layout(1, len(c.budgets), panel=3.4, top=0.55, bottom=2.1, hgap=0.15)
    counts = {}
    for ax, b in zip(lay.axes[0], c.budgets):
        df = base[np.isclose(base["intervention_budget"], b)].sort_values("prior_id")
        strat = df["baseline_optimal_strategy"].astype(int)
        counts[b] = strat.value_counts()
        c.panel(ax, df, colors=[fg.STRATEGY_COLORS[s] for s in strat])
        ax.set_title(c.budget_label(b), pad=1)
    handles = [Patch(facecolor=fg.STRATEGY_COLORS[s], edgecolor="none") for s in range(5)]
    names = [f"{s}: {fg.STRATEGY_LABELS[s]}   [" + " | ".join(str(int(counts[b].get(s, 0))) for b in c.budgets) + "]"
             for s in range(5)]
    handles.append(Line2D([], [], marker="o", ls="", mfc="white", mec=tx.INK, ms=5))
    names.append("uniform prior (1/3, 1/3, 1/3)")
    lay.fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, (lay.bottom - 0.05) / lay.H),
                   fontsize=fs(7.5), frameon=False, title_fontsize=fs(8), alignment="left",
                   title="Optimal strategy without experimentation   [grid points at budget "
                         + " | ".join(f"{b:.2f}" for b in c.budgets) + "]")
    lay.title("Optimal strategy before experimentation")
    c.note(lay.fig, extra="Exact strategy ties: investing is preferred to not investing; among interventions, "
                          "none > X1 > X2 > both.")
    c.save(lay.fig, "baseline_strategy")


def fig_contingent_strategy(c, cont: pd.DataFrame):
    grid = cont[cont["prior_id"].astype(str) != "uniform"].copy()
    grid["prior_id"] = grid["prior_id"].astype(int)
    if (grid["design"] == "other (see signal audit)").any():
        raise ValueError("an optimal allocation is not a single interventional test")
    lay = fg.Layout(len(c.budgets), 3, panel=3.0, top=0.62, bottom=1.5, hgap=0.12)
    titles = ["Before experimentation", "After a positive test result ($y = 1$)",
              "After a negative test result ($y = 0$)"]
    bands = []
    for r, b in enumerate(c.budgets):
        df = grid[np.isclose(grid["experiment_budget"], b)].sort_values("prior_id").reset_index(drop=True)
        base = df["baseline_strategy"].astype(int).to_numpy()
        tested = (df["design"] == "single interventional test").to_numpy()
        for k, col in enumerate((None, "strategy_after_y1", "strategy_after_y0")):
            if col is None:
                cols = [fg.STRATEGY_COLORS[s] for s in base]
            else:
                cols = [fg.STRATEGY_COLORS[int(a)] if t else fg._fade(fg.STRATEGY_COLORS[s])
                        for s, a, t in zip(base, df[col], tested)]
            c.panel(lay.axes[r, k], df, colors=cols)
            if r == 0:
                lay.axes[r, k].set_title(titles[k], pad=1, fontsize=fs(9.5))
        lay.row_label(r, c.budget_label(b))
        bands.append(f"{b:.2f}: " + ", ".join(
            f"$n_{{{test[2:]}}}$ = 1 at {len(g)} priors" for test, g in df[tested].groupby("test")))
    present = sorted(set(grid["baseline_strategy"].astype(int))
                     | set(grid["strategy_after_y1"].dropna().astype(int))
                     | set(grid["strategy_after_y0"].dropna().astype(int)))
    handles = [Patch(facecolor=fg.STRATEGY_COLORS[s], edgecolor="none") for s in present]
    labels = [f"{s}: {fg.STRATEGY_LABELS[s]}" for s in present]
    handles.append(Patch(facecolor=fg._fade(fg.NEUTRAL), edgecolor="none"))
    labels.append("Faded: no experiment is optimal, baseline strategy kept")
    handles.append(Line2D([], [], marker="o", ls="", mfc="white", mec=tx.INK, ms=5))
    labels.append("uniform prior (1/3, 1/3, 1/3)")
    lay.fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, (lay.bottom - 0.08) / lay.H),
                   ncol=2, fontsize=fs(7.5), frameon=False, handlelength=1.4)
    lay.title("Optimal strategy before and after experimentation")
    c.note(lay.fig, extra=f"Optimal single tests by budget: {'; '.join(bands)}. Strategy after each result uses the "
                          "restricted posterior; see results/intervention_budget/contingent_strategies.csv.")
    c.save(lay.fig, "contingent_strategy")


def fig_budget_differences(c):
    lo_b, hi_b = c.budgets
    a, b = c.by_budget[lo_b], c.by_budget[hi_b]
    if not (a["prior_id"].to_numpy() == b["prior_id"].to_numpy()).all():
        raise AssertionError("budget tables are not aligned by prior")
    pair = (hi_b, lo_b)
    diffs = [
        (b["optimal_value"] - a["optimal_value"],
         r"$V^*(\mu,%.2f) - V^*(\mu,%.2f)$" % pair, "Million euros", "value"),
        (b["n_o"] - a["n_o"],
         r"$n_o^*(\mu,%.2f) - n_o^*(\mu,%.2f)$" % pair, r"Difference in $n_o$", "int"),
        (b[c.rel].sum(axis=1) - a[c.rel].sum(axis=1),
         r"$\sum_{ij} n_{ij}^*(\mu,%.2f) - \sum_{ij} n_{ij}^*(\mu,%.2f)$" % pair,
         "Difference in total interventional scale", "int"),
        (b["probability_reconsideration"] - a["probability_reconsideration"],
         "Difference in probability of reconsideration", "Difference in probability", "cont")]
    lay = fg.Layout(2, 2, panel=3.1, top=0.55, bottom=1.2, vgap=0.95, hgap=0.25)
    for k, (vals, title, cblabel, kind) in enumerate(diffs):
        r, col = divmod(k, 2)
        ax = lay.axes[r, col]
        vals = vals.to_numpy(dtype=float)
        ticks = None
        if kind == "value":
            if (vals < -c.cal.tol).any():
                raise AssertionError("optimised value decreases with the budget")
            norm, cmap = Normalize(0, max(float(vals.max()), 1e-3)), fg.SEQUENTIAL
        elif kind == "int":
            m = max(1, int(np.abs(vals).max()))
            cmap = fg.DIVERGING.resampled(2 * m + 1)
            norm, ticks = BoundaryNorm(np.arange(-m - 0.5, m + 1.5), cmap.N), np.arange(-m, m + 1)
        else:
            m = max(float(np.abs(vals).max()), 0.05)
            cmap, norm = fg.DIVERGING, Normalize(-m, m)
        coll = c.panel(ax, a, values=vals, cmap=cmap, norm=norm, small=True)
        ax.set_title(title, pad=1, fontsize=fs(9))
        c.zero_annotation(ax, vals)
        fg._colorbar(lay.fig, coll, lay.cax(col, col, y=lay.row_bottom(r) - 0.42, shrink=0.15, scale_y=False),
                     cblabel, ticks=ticks)
    lay.title(f"Budget comparative statics: $\\omega_p$ = {hi_b:.2f} versus {lo_b:.2f}")
    c.note(lay.fig, extra="The value difference uses a sequential scale from 0 (non-negative by construction); "
                          "the other differences use diverging scales centred at 0.")
    c.save(lay.fig, "budget_comparative_statics")


def make_figures(tables: dict, cache, space, cal, out: Path) -> list[Path]:
    """Draw every figure from the stacked tables in results/intervention_budget/."""
    base = tables["baseline_strategies"]
    omega_e = sorted(tables["optimal_allocations"]["experiment_budget"].unique())
    top = base["intervention_budget"].max()
    data = {"optimal_allocations": relabel(tables["optimal_allocations"]),
            "uniform_benchmark": tables["uniform_benchmark"],
            "prior_grid": base[base["intervention_budget"] == top]}
    with plt.rc_context(fg.STYLE):
        c = InterventionBudgetContext(data, cache, space, cal, out, omega_e)
        fig_optimal_allocation(c)
        fg.fig_scales(c)
        fg.fig_expenditure(c)
        fig_value(c)
        fg.fig_reconsideration(c)
        fg.fig_strategic(c)
        fig_baseline(c, base)
        fig_contingent_strategy(c, relabel(tables["contingent_strategies"]))
        fig_budget_differences(c)
        fg.fig_theory_reconsideration(c, relabel(tables["theory_reconsideration_prior_level"]),
                                      space.excluded_theories)
    return c.paths
