from .core import Selection, Selector, solve_h
from .data import Dataset, Synthetic, SyntheticConfig
from .experiment import (
    Experiment,
    ExperimentConfig,
    RealConfig,
    RealExperiment,
    Results,
)
from .hybrid import (
    Best,
    BestConfig,
    Hybrid,
    HybridConfig,
    Oversample,
    OversampleConfig,
    Stagewise,
    StagewiseConfig,
    default_hybrids,
)
from .methods import (
    FAW,
    SNPA,
    SPA,
    SRRQR,
    VCA,
    FAWConfig,
    FAWLite,
    LiteConfig,
    MVELiteConfig,
    MVESPALite,
    Precond,
    PrecondConfig,
    SNPAConfig,
    SPAConfig,
    SRRQRConfig,
    VCAConfig,
    VCALite,
)
from .presets import book_experiments, conditioning_experiments
from .qr import strong_rrqr
