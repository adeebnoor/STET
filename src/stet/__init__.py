"""STET: status-aware minimum-churn updates for ontology-embedding suggestions.

The update rule (``stet.update``) needs only numpy. The training and evaluation code used in
the paper (``stet.models``, ``stet.data``, ``stet.elnorm``, ``stet.evaluate``) needs the
optional dependencies listed in pyproject.toml.
"""
from .update import UpdateResult, percentile_utility, update, update_cplus

__version__ = "1.0.0"
__all__ = ["UpdateResult", "percentile_utility", "update", "update_cplus"]
