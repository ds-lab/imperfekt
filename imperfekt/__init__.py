"""
imperfekt: A framework to analyze imperfections in time-series datasets.

This library provides tools for:
- Intravariable analysis of missing data patterns
- Intervariable analysis of co-occurring missingness
- Feature generation based on missingness patterns
"""

from imperfekt import datasets
from imperfekt.analysis.case_metrics import case_metrics
from imperfekt.analysis.imperfekt import Imperfekt
from imperfekt.analysis.intervariable.intervariable import IntervariableImperfection
from imperfekt.analysis.intravariable.intravariable import IntravariableImperfection
from imperfekt.analysis.irregularity.irregularity import Irregularity
from imperfekt.analysis.preliminary.preliminary import Preliminary
from imperfekt.analysis.utils.group_comparison import compare_groups, summarize
from imperfekt.analysis.utils.stratification import stratify
from imperfekt.features.core import FeatureGenerator

__version__ = "0.9.0"
__all__ = [
    "Imperfekt",
    "IntravariableImperfection",
    "IntervariableImperfection",
    "Irregularity",
    "Preliminary",
    "FeatureGenerator",
    "case_metrics",
    "compare_groups",
    "stratify",
    "summarize",
    "datasets",
    "__version__",
]
