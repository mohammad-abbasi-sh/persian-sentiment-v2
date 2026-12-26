"""Persian sentiment classification, v2.

A clean rebuild of the 2026 BiLSTM Digikala project: same architecture,
but importable modules, a zero-dependency baseline that always runs,
separate train/predict entry points, and tests.
"""

from .data import LABELS, Dataset, Example, load_csv, stratified_split
from .metrics import evaluate, format_report
from .model import NaiveBayesSentiment
from .normalize import features, mark_negation, normalize, tokenize

__version__ = "2.0.0"
__all__ = [
    "LABELS",
    "Dataset",
    "Example",
    "NaiveBayesSentiment",
    "evaluate",
    "features",
    "format_report",
    "load_csv",
    "mark_negation",
    "normalize",
    "stratified_split",
    "tokenize",
]
