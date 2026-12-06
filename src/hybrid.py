from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from .core import Matrix, Selection, Selector, argmax_tiebreak, solve_h
from .methods import SNPA, SRRQR, SNPAConfig, SRRQRConfig


def swap_ratios(X: Matrix, K: Sequence[int]) -> Matrix:
    """ratio[i, j] = vol(X[:, K] with K[i] replaced by j) / vol(X[:, K]) (Gu-Eisenstat)."""
    A_pinv = np.linalg.pinv(X[:, K])
    C = A_pinv @ X
    residual = np.linalg.norm(X - X[:, K] @ C, axis=0)
    ratio = np.hypot(C, np.linalg.norm(A_pinv, axis=1)[:, None] * residual[None, :])
    ratio[:, K] = 0.0
    return ratio


def fit(
    X: Matrix, K: Sequence[int], iters: int, H0: Matrix | None = None
) -> tuple[float, Matrix]:
    """Convex-hull fit ||X - X[:, K] H||_F with H in the capped simplex."""
    W = X[:, K]
    H = solve_h(X, W, iters, H0)
    return float(np.linalg.norm(X - W @ H)), H


# ------------------------------------------------------------------------ Hybrid
@dataclass
class HybridConfig:
    f: float = 1.0  # only propose swaps whose volume ratio exceeds f (0 = any swap)
    candidates: int = 5  # proposals tried per step, in decreasing volume ratio
    max_swaps: int = 50
    iters: int = 100  # H-solver iterations per fit evaluation (warm started)
    tol: float = 1e-3
    accept: str = (
        "fit"  # "fit": fit drops by > tol; "volume": ratio > f only; "both": ratio > f and fit rises by <= tol
    )
    record: bool = False
    label: str | None = None


def local_swaps(
    X: Matrix,
    K: list[int],
    H: Matrix,
    err: float,
    c: HybridConfig,
    trace: list[dict],
    refit: bool,
) -> tuple[list[int], Matrix, float]:
    """Swap columns of K while a proposal (largest volume ratio first) passes the `accept` rule."""
    for _ in range(c.max_swaps):
        ratio = swap_ratios(X, K)
        accepted = False
        for flat in np.argsort(-ratio, axis=None)[: c.candidates]:
            i, j = np.unravel_index(flat, ratio.shape)
            if ratio[i, j] <= c.f:
                break
            K_new = K.copy()
            K_new[i] = int(j)
            H0 = H.copy()
            H0[i] = 0.0
            H0[i, j] = 1.0
            if c.accept == "volume" and not refit:
                err_new, H_new = np.nan, H0
            else:
                err_new, H_new = fit(X, K_new, c.iters, H0)
            if (
                c.accept == "volume"
                or (c.accept == "fit" and err_new < (1 - c.tol) * err)
                or (c.accept == "both" and err_new <= (1 + c.tol) * err)
            ):
                trace.append(
                    {
                        "k": len(K),
                        "ratio": float(ratio[i, j]),
                        "fit": err_new,
                        "col_in": int(j),
                        "col_out": int(K[i]),
                    }
                )
                K, H, err = K_new, H_new, err_new
                accepted = True
                break
        if not accepted:
            break
    return K, H, err


class Hybrid(Selector):
    """Start from `start` (SNPA by default), then swap columns at rank r: SRRQR's volume ratio
    proposes, the `accept` rule decides. "fit" and "volume" each improve one quantity at every
    swap, so the search terminates; "both" is capped by max_swaps."""

    def __init__(self, start: Selector | None = None, cfg: HybridConfig | None = None):
        self.start = start or SNPA()
        self.cfg = cfg or HybridConfig()
        self.name = self.cfg.label or f"{self.start.name}+{self.cfg.accept}-swaps"

    def select(self, X: Matrix, r: int) -> Selection:
        c = self.cfg
        K = self.start.select(X, r).K.tolist()
        err, H = fit(X, K, 5 * c.iters)
        trace: list[dict] = []
        K, H, err = local_swaps(X, K, H, err, c, trace, refit=False)
        if c.accept == "volume":
            err = fit(X, K, 5 * c.iters)[0]
        info = {"swaps": len(trace), "fit": err}
        if c.record:
            info["trace"] = trace
        return Selection(np.array(K, dtype=np.int64), info)


# --------------------------------------------------------------------- Stagewise
@dataclass
class StagewiseConfig(HybridConfig):
    f: float = 1.01
    accept: str = (
        "both"  # "volume" behaves like SRRQR; "both" also guards the convex-hull fit
    )
    tol: float = 0.05  # "both": the fit may rise by at most this fraction per swap
    max_swaps: int = 20  # per rank
    snpa_iters: int = 500


class Stagewise(Selector):
    """SNPA and SRRQR fused rank by rank: add the column with the largest convex-hull residual
    (SNPA), then swap among the k selected columns while the volume grows (SRRQR), then go on.
    """

    def __init__(self, cfg: StagewiseConfig | None = None):
        self.cfg = cfg or StagewiseConfig()
        self.name = self.cfg.label or f"SNPA-SRRQR f={self.cfg.f:g} ({self.cfg.accept})"

    def select(self, X: Matrix, r: int) -> Selection:
        c = self.cfg
        n = X.shape[1]
        norms0 = np.sum(X**2, axis=0)
        residual = norms0.copy()
        K: list[int] = []
        H = np.zeros((0, n))
        trace: list[dict] = []
        for _ in range(r):
            if residual.max() <= 1e-12 * norms0.max():
                break
            p = argmax_tiebreak(residual, norms0)
            K.append(p)
            err, H = fit(X, K, c.snpa_iters, np.vstack([H, np.eye(1, n, p)]))
            K, H, err = local_swaps(X, K, H, err, c, trace, refit=True)
            residual = np.sum((X - X[:, K] @ H) ** 2, axis=0)
        info = {"swaps": len(trace), "fit": err}
        if c.record:
            info["trace"] = trace
        return Selection(np.array(K, dtype=np.int64), info)


# -------------------------------------------------------------------- Oversample
@dataclass
class OversampleConfig:
    extra: int = 5  # base selects r + extra candidates, prune keeps r of them


class Oversample(Selector):
    """`base` (SRRQR by default) picks r + extra candidate columns; `prune` (SNPA) keeps r of them."""

    def __init__(
        self,
        base: Selector | None = None,
        prune: Selector | None = None,
        cfg: OversampleConfig | None = None,
    ):
        self.base = base or SRRQR()
        self.prune = prune or SNPA()
        self.cfg = cfg or OversampleConfig()
        self.name = f"{self.base.name}+{self.cfg.extra}>{self.prune.name}"

    def select(self, X: Matrix, r: int) -> Selection:
        cand = self.base.select(X, r + self.cfg.extra).K
        keep = self.prune.select(X[:, cand], r).K
        return Selection(cand[keep], {"candidates": cand})


# -------------------------------------------------------------------------- Best
@dataclass
class BestConfig:
    iters: int = 300  # H-solver iterations used to compare the candidates


class Best(Selector):
    """Run every method and keep the K with the smallest convex-hull fit."""

    def __init__(self, methods: Sequence[Selector], cfg: BestConfig | None = None):
        self.methods = list(methods)
        self.cfg = cfg or BestConfig()
        self.name = "Best(" + ", ".join(m.name for m in self.methods) + ")"

    def select(self, X: Matrix, r: int) -> Selection:
        best: tuple[float, Selection, str] | None = None
        for m in self.methods:
            sel = m.select(X, r)
            err = fit(X, sel.K, self.cfg.iters)[0]
            if best is None or err < best[0]:
                best = (err, sel, m.name)
        err, sel, name = best
        sel.info.update({"fit": err, "chosen": name})
        sel.info.pop("trace", None)
        return sel


def default_hybrids() -> list[Selector]:
    """H1-H4 of the research outline, plus the rank-by-rank fusion H5."""
    snpa = SNPA(SNPAConfig(iters=500))
    srrqr = SRRQR(SRRQRConfig(f=1.01))
    return [
        Hybrid(snpa),  # H1: SNPA + fit-checked volume swaps
        Hybrid(srrqr),  # H2: SRRQR + fit-checked volume swaps
        Oversample(srrqr, snpa),  # H3: oversample with SRRQR, prune with SNPA
        Best([snpa, srrqr]),  # H4: keep the better of the two
        Stagewise(),  # H5: SNPA selection + SRRQR swaps at every rank
    ]
