"""abstainkit: temperature scaling, confidence and Mahalanobis abstention for classifiers."""
from .calibration import brier, ece, fit_temperature, nll, reliability_bins, softmax
from .confidence import ConfidenceAbstainer
from .mahalanobis import MahalanobisAbstainer
from .metrics import abstention_report, auroc, fpr_at_coverage, threshold_for_coverage
from .predictor import CalibratedAbstainer

__version__ = "0.3.0"
__all__ = [
    "softmax", "fit_temperature", "ece", "nll", "brier", "reliability_bins",
    "ConfidenceAbstainer", "MahalanobisAbstainer", "CalibratedAbstainer",
    "auroc", "threshold_for_coverage", "fpr_at_coverage", "abstention_report",
]
