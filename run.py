import numpy as np

from src import (
    FAW,
    SNPA,
    SPA,
    SRRQR,
    Best,
    Experiment,
    Hybrid,
    HybridConfig,
    Oversample,
    Precond,
    PrecondConfig,
    Results,
    SNPAConfig,
    SRRQRConfig,
    Stagewise,
    StagewiseConfig,
    book_experiments,
    conditioning_experiments,
)

STUDIES = ["benchmark", "swaps", "hybrid", "precond"]  # remove any you want to skip
OUT = "./exports/w49"

SVD, MVE, ITER = (
    PrecondConfig(kind="svd"),
    PrecondConfig(kind="mve"),
    PrecondConfig(rounds=3),
)


def benchmark():
    methods = [
        SPA(),
        FAW(),
        SNPA(SNPAConfig(iters=500)),
        Precond(SPA()),
        SRRQR(SRRQRConfig(f=np.inf)),
        SRRQR(SRRQRConfig(f=1.01)),
        Precond(SRRQR()),
    ]
    return methods, book_experiments(levels=30, trials=20)


def swaps():
    """How SRRQR's swaps change the volume and the recovery, under different swap policies."""
    rec = dict(record=True)
    methods = [
        SRRQR(SRRQRConfig(f=np.inf)),  # no swaps
        SRRQR(SRRQRConfig(f=1.01, **rec)),  # Gu-Eisenstat, best swap, every rank
        SRRQR(SRRQRConfig(f=1.01, swap_at="final", **rec)),  # swaps only at rank r
        SRRQR(SRRQRConfig(f=1.01, pick="first", **rec)),  # first improving swap
        SRRQR(SRRQRConfig(f=1.01, pick="random", **rec)),  # random improving swap
        SRRQR(SRRQRConfig(f=1.01, max_swaps=1, **rec)),  # swap budgets
        SRRQR(SRRQRConfig(f=1.01, max_swaps=3, **rec)),
        SRRQR(SRRQRConfig(f=1.1, **rec)),  # thresholds
        SRRQR(SRRQRConfig(f=2.0, **rec)),
    ]
    return methods, book_experiments(levels=15, trials=30)


def hybrid():
    """SNPA and SRRQR combined (H1-H4 of the outline) against their parts."""
    snpa, srrqr = SNPA(SNPAConfig(iters=500)), SRRQR(SRRQRConfig(f=1.01))
    methods = [
        SPA(),
        snpa,
        srrqr,
        Precond(srrqr, cfg=MVE),
        Hybrid(
            snpa, HybridConfig(accept="fit", record=True)
        ),  # H1: SNPA, then fit-accepted swaps
        Hybrid(
            srrqr, HybridConfig(accept="fit", record=True)
        ),  # H2: SRRQR, then fit-accepted swaps
        Oversample(srrqr, snpa),  # H3: SRRQR picks r + 5, SNPA keeps r
        Best([snpa, srrqr]),  # H4: keep the better fit
        Stagewise(
            StagewiseConfig(accept="volume", record=True)
        ),  # H5: SNPA pick + volume swaps, every rank
        Stagewise(StagewiseConfig(accept="both", tol=0.01, record=True)),
        Stagewise(StagewiseConfig(accept="both", tol=0.05, record=True)),
    ]
    return methods, book_experiments(levels=15, trials=20)


def precond():
    """Which preconditioner removes the dependence on kappa(W), for SPA and SRRQR."""
    methods = []
    for inner in [SPA(), SRRQR(SRRQRConfig(f=1.01))]:
        methods += [
            inner,
            Precond(inner, cfg=SVD),  # top-r subspace only
            Precond(inner),  # pinv(X[:, K_SPA])
            Precond(inner, first=SRRQR()),  # pinv(X[:, K_SRRQR])
            Precond(inner, cfg=ITER),  # repeat K <- inner(pinv(X[:, K]) X)
            Precond(inner, cfg=MVE),  # minimum-volume ellipsoid
        ]
    return methods, conditioning_experiments(
        conds=(0, 1, 2, 3, 4, 6, 8), levels=20, trials=10
    )


def run_study(study: str) -> Results:
    methods, experiments = {
        "benchmark": benchmark,
        "swaps": swaps,
        "hybrid": hybrid,
        "precond": precond,
    }[study]()
    out = f"{OUT}/{study}"
    print(
        f"=== {study}: {len(methods)} methods, {len(experiments)} experiments -> {out}"
    )
    results = Results.concat([Experiment(cfg).run(methods) for cfg in experiments])

    results.save(f"{out}/results.csv")
    results.save(f"{out}/summary.csv", summary=True)
    results.plot(f"{out}/figs", band=True)
    if not results.traces.empty:
        results.save(f"{out}/swaps.csv", traces=True)
        results.plot_swaps(f"{out}/figs/swaps")
    if study == "precond":
        results.plot(f"{out}/figs", metric="kappa_PW")
        results.plot_threshold(f"{out}/figs", x="cond", level=0.95)

    summary = results.summary()
    cols = [
        "experiment",
        "method",
        "accuracy",
        "accuracy_std",
        "exact",
        "max_delta_95",
        "swaps",
        "time_s",
    ]
    print(summary[[c for c in cols if c in summary]].round(3).to_string(index=False))
    return results


if __name__ == "__main__":
    all_results = {study: run_study(study) for study in STUDIES}
    print("END")
