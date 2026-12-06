from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
]
RAMP = ["#b6d5f8", "#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]
STATUS = {"good": "#0aac23", "neutral": "#9c9c9c", "bad": "#dc3c3d"}
INK, GRID = "#191919", "#e6e6e6"


def _style(ax: plt.Axes) -> None:
    ax.grid(True, which="major", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b3b3b3")
    ax.tick_params(colors="#666666")


def _series(i: int) -> dict:
    """Color in fixed order; past 8 methods the colors repeat with a dashed line."""
    return {"color": SERIES[i % 8], "linestyle": "-" if i < 8 else "--"}


def _log_x(ax: plt.Axes, x: np.ndarray) -> None:
    if x.min() > 0 and x.max() / x.min() > 100:
        ax.set_xscale("log")


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_curves(
    results, out_dir: str | Path, metric: str = "accuracy", band: bool = False
) -> None:
    """One PDF per experiment: mean metric versus noise level, one line per method."""
    df = results.df
    for name, part in df.groupby("experiment", sort=False):
        if metric not in part or part[metric].isna().all():
            continue
        grouped = part.groupby(["method", "delta"], sort=False)[metric]
        mean, std = (
            (grouped.median(), grouped.std() * 0)
            if metric == "kappa_PW"
            else (grouped.mean(), grouped.std())
        )
        std = std.fillna(0)
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for i, method in enumerate(part["method"].unique()):
            if (
                method not in mean.index.get_level_values(0)
                or mean.loc[method].isna().all()
            ):
                continue
            m, s = mean.loc[method].sort_index(), std.loc[method].sort_index()
            ax.plot(
                m.index, m.values, marker="o", ms=4, lw=2, label=method, **_series(i)
            )
            if band:
                ax.fill_between(
                    m.index, m - s, m + s, color=SERIES[i % 8], alpha=0.12, lw=0
                )
        _log_x(ax, part["delta"].to_numpy())
        ylabel = {
            "accuracy": "fraction of true columns recovered",
            "kappa_PW": "κ(PW), median over trials",
        }
        ax.set(
            xlabel="noise level δ",
            ylabel=ylabel.get(metric, metric),
            title=part["title"].iloc[0],
        )
        if metric in ("accuracy", "exact"):
            ax.set_ylim(0, 1.05)
        if metric == "kappa_PW":
            ax.set_yscale("log")
        _style(ax)
        ax.legend(
            loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, frameon=False
        )
        _save(fig, Path(out_dir) / f"{name}_{metric}{'_band' if band else ''}.pdf")


def _pick_deltas(deltas: np.ndarray, k: int = 6) -> np.ndarray:
    deltas = np.sort(np.unique(deltas))
    return deltas[
        np.unique(
            np.linspace(0, len(deltas) - 1, min(k, len(deltas))).round().astype(int)
        )
    ]


def plot_swaps(results, out_dir: str | Path) -> None:
    """Per (experiment, method): cumulative log-volume gained per swap, and good/bad swaps per run."""
    tr, df = results.traces, results.df
    if tr.empty:
        return
    tr = tr.assign(gain=np.log(tr["ratio"]))
    for (name, method), part in tr.groupby(["experiment", "method"], sort=False):
        runs = df[(df.experiment == name) & (df.method == method)]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

        shown = _pick_deltas(runs["delta"].to_numpy())
        for i, delta in enumerate(shown):
            sub = part[part.delta == delta]
            if sub.empty:
                continue
            paths = [g["gain"].cumsum().to_numpy() for _, g in sub.groupby("trial")]
            longest = max(len(p) for p in paths)
            padded = np.array(
                [np.pad(p, (0, longest - len(p)), mode="edge") for p in paths]
            )
            color = RAMP[int(round(i * (len(RAMP) - 1) / max(len(shown) - 1, 1)))]
            ax1.plot(
                np.arange(1, longest + 1),
                padded.mean(axis=0),
                color=color,
                lw=2,
                label=f"δ = {delta:.3g}",
            )
        ax1.set(
            xlabel="swap number",
            ylabel="log-volume gained so far (mean over trials)",
            title="Volume gained by the swaps",
        )
        _style(ax1)
        ax1.legend(fontsize=8, frameon=False)

        if "swaps_good" in runs:
            per_run = runs.groupby("delta")[["swaps_good", "swaps_bad", "swaps"]].mean()
            neutral = per_run["swaps"] - per_run["swaps_good"] - per_run["swaps_bad"]
            lines = [
                ("good", per_run["swaps_good"], "adds a true vertex"),
                ("neutral", neutral, "no change in recovery"),
                ("bad", per_run["swaps_bad"], "removes a true vertex"),
            ]
            for label, values, meaning in lines:
                ax2.plot(
                    per_run.index,
                    values,
                    marker="o",
                    ms=4,
                    lw=2,
                    color=STATUS[label],
                    label=f"{label}: {meaning}",
                )
            _log_x(ax2, per_run.index.to_numpy())
        ax2.set(
            xlabel="noise level δ",
            ylabel="swaps per run (mean)",
            title="Effect of each swap on recovery",
        )
        _style(ax2)
        ax2.legend(fontsize=8, frameon=False)
        fig.suptitle(f"{part['title'].iloc[0]} · {method}", fontsize=11, color=INK)
        safe = "".join(ch if ch.isalnum() else "_" for ch in method)
        _save(fig, Path(out_dir) / f"{name}_swaps_{safe}.pdf")


def plot_threshold(
    results, out_dir: str | Path, x: str = "cond", level: float = 0.95
) -> None:
    """Per mixing: largest noise level with `level` mean accuracy versus a setting, one line per method."""
    summ = results.summary()
    col = "max_delta_100" if level >= 1 else "max_delta_95"
    for mixing, part in summ.groupby("mixing", sort=False):
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for i, method in enumerate(part["method"].unique()):
            m = part[part.method == method].sort_values(x)
            ax.plot(m[x], m[col], marker="o", ms=5, lw=2, label=method, **_series(i))
        ax.set_yscale("log")
        ax.set(
            xlabel="log10 κ(W)" if x == "cond" else x,
            ylabel=f"largest δ with {level:.0%} accuracy",
            title=f"Robustness versus conditioning · {mixing}",
        )
        _style(ax)
        ax.legend(
            loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, frameon=False
        )
        _save(fig, Path(out_dir) / f"threshold_{mixing}_{col}.pdf")
