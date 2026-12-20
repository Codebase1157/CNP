"""CNP-Fusion: Calibrated Null-space Projection with Flow Matching.

Top-level package. Submodules:

    cnpfusion.ops          A, A^dag, P, P^dag, Z_r, Pi_N, noise-aware CG
    cnpfusion.wavelets     Haar DWT / IDWT (Prop. 2)
    cnpfusion.models       velocity network, HSSA block, embeddings
    cnpfusion.flow         flow matching, reflow, distillation, sampler
    cnpfusion.calibration  split-CP, weighted-CP, SAM bound, abstention
    cnpfusion.metrics      PSNR / SSIM / SAM / ERGAS, QNR, uncertainty metrics
    cnpfusion.data         readers, degradation sampler, patch builders
    cnpfusion.stats        Wilcoxon, Holm, bootstrap CI
    cnpfusion.viz          figure helpers used by the Colab notebook
"""

from importlib.metadata import PackageNotFoundError, version as _version

try:
    __version__ = _version("cnpfusion")
except PackageNotFoundError:
    __version__ = "0.1.0"

__all__ = [
    "__version__",
    "ops",
    "wavelets",
    "models",
    "flow",
    "calibration",
    "metrics",
    "data",
    "stats",
    "viz",
]
