"""Prior-simplex figures comparing costs (see run_cost_comparative_statics.py).

Same palette, panel geometry, strategy colours and file names as figures.py.  An
allocation has the same colour in every cost figure, and the benchmark allocations
keep their benchmark colours.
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

SYMBOL = {"k1": "k_1", "k2": "k_2", "kappa_I": r"\kappa_I"}
MEANING = {"k1": "cost of intervening on X1", "k2": "cost of intervening on X2", "kappa_I": "cost of one unit of test"}


class CostContext(fg.FigureContext):
    def __init__(self, sol, cache, space, cal, out: Path, levels, bench):
        self.cache, self.space, self.cal, self.out = cache, space, cal, Path(out)
        self.sol, self.levels, self.bench = sol, levels, bench
        self.low = cal.fl("min_weight")
        self.step = tx.lattice_step(cal.G, self.low)
        self.n_priors = (cal.G + 1) * (cal.G + 2) // 2
        self.uniform_w = np.full(3, 1 / 3)
        self.paths: list[Path] = []
        self.color = self._allocation_colors()

    def at(self, **costs) -> pd.DataFrame:
        """Solution of every prior at the benchmark costs, except those given."""
        want = {**self.bench, **costs}
        mask = np.logical_and.reduce([np.isclose(self.sol[k], v) for k, v in want.items()])
        df = self.sol[mask].sort_values("prior_id").reset_index(drop=True)
        if len(df) != self.n_priors:
            raise ValueError(f"no complete solution at {want}")
        return df

    def _allocation_colors(self) -> dict:
        zero = self.cache.zero_index
        shown = [self.at(**{c: x}) for c, xs in self.levels.items() for x in xs]
        shown += [self.at(k1=a, kappa_I=b) for a in self.levels["k1"] for b in self.levels["kappa_I"]]
        counts = pd.concat(shown)["allocation_id"].value_counts()
        bench = sorted(set(self.at()["allocation_id"]) - {zero})
        rest = sorted((a for a in counts.index if a != zero and a not in bench), key=lambda a: (-counts[a], a))
        order = bench + rest
        return {zero: fg.NEUTRAL, **{a: fg.CATEGORICAL[k] if k < len(fg.CATEGORICAL) else fg.OTHER
                                     for k, a in enumerate(order)}}

    def label(self, cost, x) -> str:
        star = " (benchmark)" if np.isclose(x, self.bench[cost]) else ""
        return f"${SYMBOL[cost]}$ = {x:.2f}{star}"

    def note(self, fig, extra: str = "", y_in: float = 0.06):
        super().note(fig, extra, y_in)

    def held(self, *varied) -> str:
        fixed = ", ".join(f"${SYMBOL[k]}$ = {v:.2f}" for k, v in self.bench.items() if k not in varied)
        return f"Held fixed: {fixed}. Budgets do not bind."

    def save(self, fig, stem: str):
        path = self.out / stem
        path.parent.mkdir(parents=True, exist_ok=True)
        for ext, kw in (("png", {"dpi": 300}), ("pdf", {"metadata": {"CreationDate": None}})):
            target = path.with_name(f"{path.name}.{ext}")
            fig.savefig(target, **kw)
            self.paths.append(target)
        plt.close(fig)


def _legend(lay, handles, labels, title=None, ncol=1):
    handles = handles + [Line2D([], [], marker="o", ls="", mfc="white", mec=tx.INK, ms=5)]
    labels = labels + ["uniform prior (1/3, 1/3, 1/3)"]
    lay.fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, (lay.bottom - 0.05) / lay.H), ncol=ncol,
                   fontsize=fs(7.5), frameon=False, handlelength=1.4, alignment="left", title=title, title_fontsize=fs(8))


def _allocation_legend(c, frames, count=True):
    zero = c.cache.zero_index
    present = [a for a in c.color if any((df["allocation_id"] == a).any() for df in frames)]
    handles, labels = [], []
    for a in sorted(present, key=lambda a: (a != zero, list(c.color).index(a))):
        vec = "(" + ", ".join(str(int(x)) for x in c.cache.alloc_array[a]) + ")"
        text = f"{vec}   {c.allocation_description(a)}"
        if count:
            text += "   [" + " | ".join(str(int((df["allocation_id"] == a).sum())) for df in frames) + "]"
        handles.append(Patch(facecolor=c.color[a], edgecolor="none"))
        labels.append(text)
    return handles, labels


def _two_by_two(c, cost, bottom):
    lay = fg.Layout(2, 2, panel=3.1, top=0.55, bottom=bottom, vgap=0.3, hgap=0.15)
    return lay, list(zip(lay.axes.flat, c.levels[cost]))


def fig_optimal_allocation(c, cost):
    frames = [c.at(**{cost: x}) for x in c.levels[cost]]
    handles, labels = _allocation_legend(c, frames)
    lay, panels = _two_by_two(c, cost, 0.75 + 0.2 * (len(labels) + 2))
    for (ax, x), df in zip(panels, frames):
        c.panel(ax, df, colors=[c.color[a] for a in df["allocation_id"]])
        ax.set_title(c.label(cost, x), pad=1)
    _legend(lay, handles, labels, r"Optimal allocation $(n_o, n_{12}, n_{21}, n_{1D}, n_{2D})$   [grid points at "
            f"${SYMBOL[cost]}$ = " + " | ".join(f"{x:.2f}" for x in c.levels[cost]) + "]")
    lay.title(f"Optimal experimental allocation by {MEANING[cost]}")
    c.note(lay.fig, c.held(cost))
    c.save(lay.fig, f"{cost}/optimal_allocation")


def fig_baseline(c, cost):
    frames = [c.at(**{cost: x}) for x in c.levels[cost]]
    lay, panels = _two_by_two(c, cost, 2.1)
    for (ax, x), df in zip(panels, frames):
        c.panel(ax, df, colors=[fg.STRATEGY_COLORS[s] for s in df["baseline_optimal_strategy"]])
        ax.set_title(c.label(cost, x), pad=1)
    handles = [Patch(facecolor=fg.STRATEGY_COLORS[s], edgecolor="none") for s in range(5)]
    labels = [f"{s}: {fg.STRATEGY_LABELS[s]}   ["
              + " | ".join(str(int((df["baseline_optimal_strategy"] == s).sum())) for df in frames) + "]" for s in range(5)]
    _legend(lay, handles, labels, "Optimal strategy without experimentation   [grid points at "
            f"${SYMBOL[cost]}$ = " + " | ".join(f"{x:.2f}" for x in c.levels[cost]) + "]")
    lay.title(f"Optimal strategy before experimentation by {MEANING[cost]}")
    c.note(lay.fig, c.held(cost))
    c.save(lay.fig, f"{cost}/baseline_strategy")


def fig_strategic(c, cost):
    """Rows = cost levels; columns = strategy after optimal experimentation and value of experimentation."""
    cols = ["probability_investment", "probability_invest_policy2", "probability_invest_both_policies",
            "net_value_of_experimentation"]
    titles = ["Probability of\ninvestment", "Probability of\nintervening on X2 only", "Probability of\nintervening on both",
              "Net value of\nexperimentation"]
    frames = [c.at(**{cost: x}) for x in c.levels[cost]]
    hi = max(1e-3, max(df[cols[-1]].max() for df in frames))
    norms = [Normalize(0, 1)] * 3 + [Normalize(0, hi)]
    lay = fg.Layout(len(frames), 4, panel=2.3, top=0.78, bottom=1.1)
    for r, (x, df) in enumerate(zip(c.levels[cost], frames)):
        for k, col in enumerate(cols):
            coll = c.panel(lay.axes[r, k], df, values=df[col], cmap=fg.SEQUENTIAL, norm=norms[k], small=True, ticks=(k == 0))
            if r == 0:
                lay.axes[r, k].set_title(titles[k], pad=1, fontsize=fs(9))
            if r == len(frames) - 1 and k in (0, 3):
                fg._colorbar(lay.fig, coll, lay.cax(0 if k == 0 else 3, 2 if k == 0 else 3, y=0.66),
                             "Probability (common scale)" if k == 0 else "Million euros")
        lay.row_label(r, f"${SYMBOL[cost]}$ = {x:.2f}")
    lay.title(f"Strategic response to optimal experimentation by {MEANING[cost]}")
    c.note(lay.fig, c.held(cost))
    c.save(lay.fig, f"{cost}/strategic_response")


def fig_cross_grid(c):
    """Optimal allocation for every combination of the k1 and kappa_I levels."""
    rows, cols = c.levels["k1"], c.levels["kappa_I"]
    frames = {(a, b): c.at(k1=a, kappa_I=b) for a in rows for b in cols}
    handles, labels = _allocation_legend(c, list(frames.values()), count=False)
    lay = fg.Layout(len(rows), len(cols), panel=2.3, top=0.62, bottom=0.6 + 0.2 * (len(labels) // 2 + 2))
    for r, a in enumerate(rows):
        for k, b in enumerate(cols):
            df = frames[a, b]
            c.panel(lay.axes[r, k], df, colors=[c.color[x] for x in df["allocation_id"]], small=True, ticks=(k == 0))
            if r == 0:
                lay.axes[r, k].set_title(c.label("kappa_I", b), pad=1, fontsize=fs(9))
        lay.row_label(r, f"$k_1$ = {a:.2f}")
    _legend(lay, handles, labels, r"Optimal allocation $(n_o, n_{12}, n_{21}, n_{1D}, n_{2D})$", ncol=2)
    lay.title(r"Optimal experimental allocation by $k_1$ and $\kappa_I$")
    c.note(lay.fig, c.held("k1", "kappa_I"))
    c.save(lay.fig, "k1_kappa_I/optimal_allocation")


def fig_cross_effects(c, cross, increases):
    """Response of each activity to a higher cost of the other: blue = substitutes, red = complements."""
    arrow = lambda k: f"${SYMBOL[k]}$: {increases[k][0]:.2f} → {increases[k][1]:.2f}"
    panels = [("d_tests_when_k1_rises", f"Tests when {arrow('k1')}", "Change in number of tests", "int"),
              ("d_probability_intervene_X1_when_kappa_I_rises", f"Intervention on X1 when {arrow('kappa_I')}",
               "Change in probability", "cont"),
              ("d_tests_when_k2_rises", f"Tests when {arrow('k2')}", "Change in number of tests", "int"),
              ("d_probability_intervene_X2_when_kappa_I_rises", f"Intervention on X2 when {arrow('kappa_I')}",
               "Change in probability", "cont")]
    lay = fg.Layout(2, 2, panel=3.4, top=0.55, bottom=1.15, vgap=0.85, hgap=0.3)
    m_int = max(1, *(int(np.abs(cross[col]).max()) for col, *_, kind in panels if kind == "int"))
    for k, (col, title, label, kind) in enumerate(panels):
        r, q = divmod(k, 2)
        vals = cross[col].to_numpy(dtype=float)
        if kind == "int":
            cmap = fg.DIVERGING.resampled(2 * m_int + 1)
            norm, ticks = BoundaryNorm(np.arange(-m_int - 0.5, m_int + 1.5), cmap.N), np.arange(-m_int, m_int + 1)
        else:
            cmap, norm, ticks = fg.DIVERGING, Normalize(-1, 1), None
        ax = lay.axes[r, q]
        coll = c.panel(ax, cross, values=vals, cmap=cmap, norm=norm, small=True)
        ax.set_title(title, pad=1, fontsize=fs(9))
        c.zero_annotation(ax, vals)
        fg._colorbar(lay.fig, coll, lay.cax(q, q, y=lay.row_bottom(r) - 0.42, shrink=0.15, scale_y=False), label, ticks=ticks)
    lay.title("Cross-price effects between experiments and interventions")
    c.note(lay.fig, "Blue: the activity rises when the other becomes more expensive (substitutes). Red: it falls "
                    "(complements). Other costs at the benchmark; budgets do not bind.")
    c.save(lay.fig, "cross_cost_effects")


def make_figures(sol, cross, cache, space, cal, out: Path, levels: dict, bench: dict, increases: dict) -> list[Path]:
    with plt.rc_context(fg.STYLE):
        c = CostContext(sol, cache, space, cal, out, levels, bench)
        for cost in levels:
            fig_optimal_allocation(c, cost)
            if cost != "kappa_I":                    # the strategy before experimenting does not depend on kappa_I
                fig_baseline(c, cost)
            fig_strategic(c, cost)
        fig_cross_grid(c)
        fig_cross_effects(c, cross.sort_values("prior_id"), increases)
    return c.paths
