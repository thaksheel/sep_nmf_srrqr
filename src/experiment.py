from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from . import metrics
from .core import Selection, Selector
from .data import Dataset, Synthetic, SyntheticConfig


def evaluate(
    method: Selector, data: Dataset, fit_iters: int = 0
) -> tuple[dict, list[dict]]:
    """Run one method on one data set; return its scores and its per-swap trace (if recorded)."""
    t0 = time.perf_counter()
    try:
        sel = method.select(data.X, data.r)
    except Exception as exc:
        sel = Selection(np.array([], dtype=np.int64), {"error": repr(exc)})
    row = {
        "method": method.name,
        "time_s": time.perf_counter() - t0,
        "swaps": sel.info.get("swaps", np.nan),
        "failed": "error" in sel.info,
    }
    K = sel.K
    if data.K_true is not None:
        row["accuracy"] = metrics.accuracy(K, data.K_true)
        row["exact"] = float(row["accuracy"] == 1.0)
        if len(K) == data.r:
            gap = metrics.logvol(data.X, K) - metrics.logvol(data.X, data.K_true)
            row["logvol_gap"] = gap if np.isfinite(gap) else np.nan
    if data.W is not None and len(K):
        row["q2"] = metrics.q2(data.W, data.X, K)
        row["angle_deg"] = metrics.spectral_angle(data.W, data.X, K)
        if "P" in sel.info:
            row["kappa_PW"] = float(np.linalg.cond(sel.info["P"] @ data.W))
    if fit_iters and len(K):
        row["fit_error"] = metrics.fit_error(data.X, K, fit_iters)

    trace = sel.info.get("trace", [])
    truth = set(data.K_true.tolist()) if data.K_true is not None else None
    for step, swap in enumerate(trace, start=1):
        swap["step"] = step
        if truth is not None:
            gained, lost = swap["col_in"] in truth, swap["col_out"] in truth
            swap["kind"] = (
                "good"
                if gained and not lost
                else "bad" if lost and not gained else "neutral"
            )
    if "trace" in sel.info and truth is not None:
        kinds = [t["kind"] for t in trace]
        row["swaps_good"], row["swaps_bad"] = kinds.count("good"), kinds.count("bad")
    return row, trace


# -------------------------------------------------------------------- synthetic
@dataclass
class ExperimentConfig:
    name: str
    title: str
    data: SyntheticConfig = field(default_factory=SyntheticConfig)
    deltas: NDArray[np.float64] = field(default_factory=lambda: np.linspace(0, 1, 10))
    trials: int = 20
    seed: int = 2020
    fit_iters: int = 0  # > 0 also records the fit error (slower)


class Experiment:
    """Accuracy of each method versus noise level on synthetic near-separable data."""

    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg
        self.data = Synthetic(cfg.data)

    def run(self, methods: Sequence[Selector], progress: bool = True) -> "Results":
        c = self.cfg
        setting = {
            "mixing": c.data.mixing,
            "ill_conditioned": c.data.ill_conditioned,
            "cond": c.data.cond,
        }
        rows, traces = [], []
        for i, delta in enumerate(c.deltas):
            for t in range(c.trials):
                # trial t sees the same W, H and noise direction at every delta (paired curves)
                data = self.data.sample(
                    float(delta), np.random.default_rng([c.seed, t])
                )
                for method in methods:
                    key = {
                        "experiment": c.name,
                        "title": c.title,
                        "delta": float(delta),
                        "trial": t,
                    }
                    row, trace = evaluate(method, data, c.fit_iters)
                    rows.append(key | setting | row)
                    traces += [key | {"method": method.name} | swap for swap in trace]
            if progress:
                print(
                    f"\r{c.name}: noise level {i + 1}/{len(c.deltas)}",
                    end="",
                    flush=True,
                )
        if progress:
            print()
        return Results(pd.DataFrame(rows), pd.DataFrame(traces))


# ------------------------------------------------------------------------- real
@dataclass
class RealConfig:
    fit_iters: int = 200


class RealExperiment:
    """Score each method on a real data set (fit error, and angle to a reference W if given)."""

    def __init__(self, data: Dataset, cfg: RealConfig | None = None):
        self.data, self.cfg = data, cfg or RealConfig()

    def run(self, methods: Sequence[Selector]) -> "Results":
        key = {"experiment": self.data.name, "title": self.data.name}
        rows = [key | evaluate(m, self.data, self.cfg.fit_iters)[0] for m in methods]
        return Results(pd.DataFrame(rows))


# ---------------------------------------------------------------------- results
class Results:
    """`df`: one row per (experiment, noise level, trial, method).
    `traces`: one row per swap, for methods that record them."""

    def __init__(self, df: pd.DataFrame, traces: pd.DataFrame | None = None):
        self.df = df
        self.traces = traces if traces is not None else pd.DataFrame()

    @classmethod
    def concat(cls, parts: Sequence["Results"]) -> "Results":
        traces = [p.traces for p in parts if not p.traces.empty]
        return cls(
            pd.concat([p.df for p in parts], ignore_index=True),
            pd.concat(traces, ignore_index=True) if traces else None,
        )

    def curves(self, metric: str = "accuracy", stat: str = "mean") -> pd.DataFrame:
        """Metric per (experiment, delta) x method, aggregated over trials (stat: mean, std, ...)."""
        return self.df.pivot_table(
            index=["experiment", "delta"],
            columns="method",
            values=metric,
            aggfunc=stat,
            sort=False,
        )

    def summary(self) -> pd.DataFrame:
        """One row per (experiment, method): mean of every metric, the trial-to-trial std of
        accuracy (averaged over noise levels), and Table 7.2-style thresholds."""
        keys = ["experiment", "method"]
        skip = ("delta", "trial", "cond")
        numeric = [c for c in self.df.select_dtypes("number").columns if c not in skip]
        out = self.df.groupby(keys, sort=False)[numeric].mean().reset_index()
        if "kappa_PW" in self.df:  # spans many orders of magnitude: report the median
            out["kappa_PW"] = out.set_index(keys).index.map(
                self.df.groupby(keys)["kappa_PW"].median()
            )
        meta = [c for c in ("mixing", "ill_conditioned", "cond") if c in self.df]
        if meta:
            out = out.merge(
                self.df.groupby("experiment", sort=False)[meta].first().reset_index(),
                on="experiment",
            )
        if "delta" in self.df and "accuracy" in self.df:
            by_delta = self.df.groupby(keys + ["delta"])["accuracy"]
            out["accuracy_std"] = out.set_index(keys).index.map(
                by_delta.std().groupby(keys).mean()
            )
            curve = by_delta.mean().sort_index()
            for level, col in [(1.0, "max_delta_100"), (0.95, "max_delta_95")]:
                out[col] = [
                    _last_delta_above(curve.loc[e, m], level)
                    for e, m in zip(out.experiment, out.method)
                ]
        return out

    def save(
        self, path: str | Path, summary: bool = False, traces: bool = False
    ) -> None:
        """Save the rows, the summary or the swap traces as .csv, .xlsx, .parquet or .pkl."""
        df = self.summary() if summary else self.traces if traces else self.df
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        writers = {".csv": df.to_csv, ".xlsx": df.to_excel, ".parquet": df.to_parquet}
        if path.suffix == ".pkl":
            df.to_pickle(path)
        elif path.suffix in writers:
            writers[path.suffix](path, index=False)
        else:
            raise ValueError(f"Unsupported file type {path.suffix}")

    @classmethod
    def load(cls, path: str | Path, traces: str | Path | None = None) -> "Results":
        readers = {
            ".csv": pd.read_csv,
            ".xlsx": pd.read_excel,
            ".parquet": pd.read_parquet,
            ".pkl": pd.read_pickle,
        }
        read = lambda p: readers[Path(p).suffix](p)
        return cls(read(path), read(traces) if traces else None)

    def plot(
        self, out_dir: str | Path, metric: str = "accuracy", band: bool = False
    ) -> None:
        """Metric versus noise level, one PDF per experiment; band=True shades mean +- std over trials."""
        from .plots import plot_curves

        plot_curves(self, out_dir, metric, band)

    def plot_swaps(self, out_dir: str | Path) -> None:
        """Volume gained per swap and good/bad swap counts, one PDF per (experiment, method)."""
        from .plots import plot_swaps

        plot_swaps(self, out_dir)

    def plot_threshold(
        self, out_dir: str | Path, x: str = "cond", level: float = 0.95
    ) -> None:
        """Largest noise level with `level` accuracy versus a setting (e.g. log10 kappa(W))."""
        from .plots import plot_threshold

        plot_threshold(self, out_dir, x, level)


def _last_delta_above(curve: pd.Series, level: float) -> float:
    curve = curve.sort_index()
    ok = (curve >= level - 1e-12).to_numpy()
    if not ok[0]:
        return np.nan
    return float(curve.index[len(ok) - 1 if ok.all() else np.argmin(ok) - 1])
