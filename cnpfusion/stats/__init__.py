"""Statistical tests used in the paper."""
from .tests import wilcoxon_signed_rank, holm_correction, bootstrap_ci

__all__ = ["wilcoxon_signed_rank", "holm_correction", "bootstrap_ci"]
