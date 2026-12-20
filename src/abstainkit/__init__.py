"""abstainkit: temperature scaling, Mahalanobis abstention and (experimental) certified error budgets."""
from .calibration import brier, ece, fit_temperature, nll, reliability_bins, softmax
from .certify import Answer, Certificate, Guard, certify_threshold, samples_needed
from .mahalanobis import MahalanobisAbstainer
from .metrics import abstention_report, auroc, fpr_at_coverage, threshold_for_coverage
from .predictor import CalibratedAbstainer

__version__ = "0.2.1"
__all__ = [
    "softmax", "fit_temperature", "ece", "nll", "brier", "reliability_bins",
    "MahalanobisAbstainer", "CalibratedAbstainer",
    "auroc", "threshold_for_coverage", "fpr_at_coverage", "abstention_report",
    "Guard", "Certificate", "Answer", "certify_threshold", "samples_needed",
]
