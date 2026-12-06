from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .core import Matrix, Selection, Selector, argmax_tiebreak, l1_normalize, solve_h
from .qr import strong_rrqr


def _spa(X: Matrix, r: int) -> list[int]:
    R = np.array(X, dtype=float, copy=True)
    norms0 = np.sum(R**2, axis=0)
    norms = norms0.copy()
    K: list[int] = []
    for _ in range(r):
        if norms.max() <= 1e-12 * norms0.max():
            break
        p = argmax_tiebreak(norms, norms0)
        K.append(p)
        u = R[:, p] / np.linalg.norm(R[:, p])
        R -= np.outer(u, u @ R)
        norms = np.sum(R**2, axis=0)
    return K


# --------------------------------------------------------------------------- SPA
@dataclass
class SPAConfig:
    normalize: bool = False


class SPA(Selector):
    """Successive projection algorithm (Gillis, Alg. 7.1)."""

    def __init__(self, cfg: SPAConfig | None = None):
        self.cfg = cfg or SPAConfig()
        self.name = "SPA"

    def select(self, X: Matrix, r: int) -> Selection:
        Y = l1_normalize(X) if self.cfg.normalize else X
        return Selection(np.array(_spa(Y, r), dtype=np.int64))


# --------------------------------------------------------------------------- FAW
@dataclass
class FAWConfig:
    normalize: bool = False
    passes: int = 1  # 1 = FAW; more passes = N-FINDR-style local search


class FAW(Selector):
    """SPA, then replace each index by the column farthest from the span of the others (Alg. 7.2)."""

    def __init__(self, cfg: FAWConfig | None = None):
        self.cfg = cfg or FAWConfig()
        self.name = "FAW" if self.cfg.passes == 1 else f"FAW x{self.cfg.passes}"

    def select(self, X: Matrix, r: int) -> Selection:
        Y = l1_normalize(X) if self.cfg.normalize else X
        K = _spa(Y, r)
        swaps = 0
        for _ in range(self.cfg.passes):
            for i in range(len(K)):
                Q, _ = np.linalg.qr(Y[:, K[:i] + K[i + 1 :]])
                R = Y - Q @ (Q.T @ Y)
                best = int(np.argmax(np.sum(R**2, axis=0)))
                swaps += best != K[i]
                K[i] = best
        return Selection(np.array(K, dtype=np.int64), {"swaps": swaps})


# -------------------------------------------------------------------------- SNPA
@dataclass
class SNPAConfig:
    iters: int = 500
    normalize: bool = False
    sum_to_one: bool = False  # False: sum(h) <= 1, True: sum(h) = 1


class SNPA(Selector):
    """Successive nonnegative projection algorithm (Gillis, Alg. 7.3)."""

    def __init__(self, cfg: SNPAConfig | None = None):
        self.cfg = cfg or SNPAConfig()
        self.name = "SNPA"

    def select(self, X: Matrix, r: int) -> Selection:
        Y = l1_normalize(X) if self.cfg.normalize else X
        n = Y.shape[1]
        norms0 = np.sum(Y**2, axis=0)
        residual = norms0.copy()
        K: list[int] = []
        H = None
        for _ in range(r):
            if residual.max() <= 1e-12 * norms0.max():
                break
            p = argmax_tiebreak(residual, norms0)
            K.append(p)
            W = Y[:, K]
            H0 = None if H is None else np.vstack([H, np.eye(1, n, p)])
            H = solve_h(Y, W, self.cfg.iters, H0, self.cfg.sum_to_one)
            residual = np.sum((Y - W @ H) ** 2, axis=0)
        return Selection(np.array(K, dtype=np.int64), {"H": H})


# ------------------------------------------------------------------------- SRRQR
@dataclass
class SRRQRConfig:
    f: float = 1.01  # np.inf = QR with column pivoting (no swaps)
    normalize: bool = False
    max_swaps: int = 10_000  # swap budget
    swap_at: str = "all"  # "all": every rank k <= r; "final": only at k = r
    pick: str = "best"  # "best", "first" or "random" improving swap
    seed: int = 0  # for pick="random"
    record: bool = False  # keep the per-swap trace (volume ratio, columns in/out)
    label: str | None = None  # overrides the generated name


class SRRQR(Selector):
    """Strong rank-revealing QR (Gu & Eisenstat): QRCP + swaps that grow the volume by more than f."""

    def __init__(self, cfg: SRRQRConfig | None = None):
        self.cfg = c = cfg or SRRQRConfig()
        name = "QRCP" if np.isinf(c.f) else f"SRRQR f={c.f:g}"
        name += " (L1)" if c.normalize else ""
        name += f" max={c.max_swaps}" if c.max_swaps != 10_000 else ""
        name += " final" if c.swap_at == "final" else ""
        name += f" {c.pick}" if c.pick != "best" else ""
        self.name = c.label or name

    def select(self, X: Matrix, r: int) -> Selection:
        c = self.cfg
        Y = l1_normalize(X) if c.normalize else X
        trace = [] if c.record else None
        _, R, P, _, swaps = strong_rrqr(
            Y,
            r=r,
            f=c.f,
            max_swaps=c.max_swaps,
            swap_at=c.swap_at,
            pick=c.pick,
            rng=np.random.default_rng(c.seed),
            trace=trace,
        )
        info = {"swaps": swaps}
        if trace is not None:
            info["trace"] = trace
        return Selection(P[:r].copy(), info)


def mve_shape(Y: Matrix, r: int, tol: float = 1e-3, max_iter: int = 5000) -> Matrix:
    """A with {y : y^T A y <= 1} the minimum-volume centered ellipsoid containing the columns of Y
    (Khachiyan / Todd iterations)."""
    n = Y.shape[1]
    u = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        g = np.sum(Y * np.linalg.solve((Y * u) @ Y.T, Y), axis=0)
        j = int(np.argmax(g))
        if g[j] <= r * (1 + tol):
            break
        step = (g[j] / r - 1) / (g[j] - 1)
        u *= 1 - step
        u[j] += step
    return np.linalg.inv((Y * u) @ Y.T) / r


def mve_transform(X: Matrix, r: int, tol: float = 1e-3) -> Matrix:
    """Project onto the top-r subspace, then map the minimum-volume ellipsoid to the unit ball."""
    Y = np.linalg.svd(X, full_matrices=False)[0][:, :r].T @ X
    return np.linalg.cholesky(mve_shape(Y, r, tol)).T @ Y


@dataclass
class PrecondConfig:
    kind: str = (
        "pinv"  # "pinv": pinv(X[:, K0]) with K0 from `first`; "svd": top-r subspace; "mve": min-volume ellipsoid
    )
    rounds: int = (
        1  # pinv only: repeat K <- method(pinv(X[:, K]) X) up to this many times
    )
    mve_tol: float = 1e-3


class Precond(Selector):
    """Run `method` on P @ X; indices refer to the original columns. info["P"] holds the last P."""

    def __init__(
        self,
        method: Selector,
        first: Selector | None = None,
        cfg: PrecondConfig | None = None,
    ):
        self.method, self.first = method, first or SPA()
        self.cfg = cfg or PrecondConfig()
        prefix = {"svd": "SVD", "mve": "MVE"}.get(self.cfg.kind, self.first.name)
        self.name = f"{prefix}-{method.name}"
        if self.cfg.kind == "pinv" and self.cfg.rounds > 1:
            self.name += f" x{self.cfg.rounds}"

    def operator(self, X: Matrix, r: int, K: NDArray | None = None) -> Matrix:
        """The r x m preconditioner P."""
        U = np.linalg.svd(X, full_matrices=False)[0][:, :r].T
        if self.cfg.kind == "svd":
            return U
        if self.cfg.kind == "mve":
            return np.linalg.cholesky(mve_shape(U @ X, r, self.cfg.mve_tol)).T @ U
        K = self.first.select(X, r).K if K is None else K
        return np.linalg.pinv(X[:, K])

    def select(self, X: Matrix, r: int) -> Selection:
        P = self.operator(X, r)
        sel = self.method.select(P @ X, r)
        for _ in range(self.cfg.rounds - 1 if self.cfg.kind == "pinv" else 0):
            P = self.operator(X, r, sel.K)
            new = self.method.select(P @ X, r)
            if set(new.K.tolist()) == set(sel.K.tolist()):
                break
            sel = new
        sel.info["P"] = P
        return sel


# --------------------------------------------------------------------------- VCA
def _normalize(X: Matrix, norm: str) -> Matrix:
    if norm == "l2":
        return X / (np.linalg.norm(X, axis=0, keepdims=True) + 1e-16)
    if norm == "l1":
        return X / (np.sum(np.abs(X), axis=0, keepdims=True) + 1e-16)
    return X


@dataclass
class VCAConfig:
    normalize: str = "none"  # "none", "l1" or "l2"
    seed: int = 0


class VCA(Selector):
    """Vertex component analysis: project onto the top-r subspace, then pick argmax |f^T x|
    for random directions f orthogonal to the columns already selected (Nascimento & Bioucas-Dias).
    """

    def __init__(self, cfg: VCAConfig | None = None):
        self.cfg = cfg or VCAConfig()
        self.name = "VCA"

    def select(self, X: Matrix, r: int) -> Selection:
        Y = _normalize(X, self.cfg.normalize)
        Y = np.linalg.svd(Y, full_matrices=False)[0][:, :r].T @ Y
        rng = np.random.default_rng(self.cfg.seed)
        A = np.zeros((r, 0))
        K: list[int] = []
        for _ in range(r):
            w = rng.standard_normal(r)
            f = w - A @ np.linalg.lstsq(A, w, rcond=None)[0] if A.shape[1] else w
            k = int(np.argmax(np.abs((f / np.linalg.norm(f)) @ Y)))
            K.append(k)
            A = np.column_stack([A, Y[:, k]])
        return Selection(np.array(K, dtype=np.int64))


@dataclass
class LiteConfig:
    normalize: str = "l2"  # "none", "l1" or "l2"
    seed: int = 0


class VCALite(Selector):
    """Port of vca() from separable_nmf.py: argmax along independent random directions."""

    def __init__(self, cfg: LiteConfig | None = None):
        self.cfg = cfg or LiteConfig()
        self.name = "VCA-lite"

    def select(self, X: Matrix, r: int) -> Selection:
        Y = _normalize(X, self.cfg.normalize)
        rng = np.random.default_rng(self.cfg.seed)
        K: list[int] = []
        for _ in range(r):
            d = rng.standard_normal(Y.shape[0])
            k = int(np.argmax((d / (np.linalg.norm(d) + 1e-16)) @ Y))
            if k in K:
                rest = np.setdiff1d(np.arange(Y.shape[1]), K)
                k = int(rest[np.argmax(np.sum(Y[:, rest] ** 2, axis=0))])
            K.append(k)
        return Selection(np.array(K, dtype=np.int64))


class FAWLite(Selector):
    """Port of faw() from separable_nmf.py: greedy score, reduced by similarity to chosen columns."""

    def __init__(self, cfg: LiteConfig | None = None):
        self.cfg = cfg or LiteConfig(normalize="l1")
        self.name = "FAW-lite"

    def select(self, X: Matrix, r: int) -> Selection:
        Y = _normalize(X, self.cfg.normalize)
        scores = np.sum(np.abs(Y), axis=0)
        K: list[int] = []
        for _ in range(r):
            k = int(np.argmax(scores))
            if k in K:
                scores[k] = -np.inf
                k = int(np.argmax(scores))
            K.append(k)
            scores = scores - np.maximum(Y[:, k] @ Y, 0.0)
        return Selection(np.array(K, dtype=np.int64))


@dataclass
class MVELiteConfig:
    mode: str = (
        "none"  # "none", "svd" or "random": linear reduction to r dims before SPA
    )
    normalize: bool = True  # L1-normalize before SPA, as the original code did
    seed: int = 0


class MVESPALite(Selector):
    """Port of _mvespa_indices(): a linear reduction to r dims, then SPA. No ellipsoid is computed."""

    def __init__(self, cfg: MVELiteConfig | None = None):
        self.cfg = cfg or MVELiteConfig()
        self.name = f"MVE-SPA-lite ({self.cfg.mode})"

    def select(self, X: Matrix, r: int) -> Selection:
        if self.cfg.mode == "svd":
            Y = np.linalg.svd(X, full_matrices=False)[0][:, :r].T @ X
        elif self.cfg.mode == "random":
            P = np.random.default_rng(self.cfg.seed).standard_normal((r, X.shape[0]))
            Y = (P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-16)) @ X
        else:
            Y = X
        Y = l1_normalize(Y) if self.cfg.normalize else Y
        return Selection(np.array(_spa(Y, r), dtype=np.int64))
