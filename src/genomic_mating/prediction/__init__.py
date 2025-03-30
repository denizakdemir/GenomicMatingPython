# src/genomic_mating/prediction/__init__.py
"""
Genomic Prediction Module

This module contains functions for predicting genetic values using various models.
"""

from .gblup import calculate_gblup
from .rrblup import calculate_rrblup
from .bayesian_ridge import calculate_bayesian_ridge
from .bayesb import calculate_bayesb
from .bayesa import calculate_bayesa # Add BayesA import
from .bayesc import calculate_bayesc # Add BayesC import

__all__ = [
    "calculate_gblup",
    "calculate_rrblup",
    "calculate_bayesian_ridge",
    "calculate_bayesb",
    "calculate_bayesa", # Add BayesA to __all__
    "calculate_bayesc", # Add BayesC to __all__
]
