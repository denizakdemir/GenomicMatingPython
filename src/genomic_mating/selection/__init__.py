# src/genomic_mating/selection/__init__.py
"""
Selection and Mate Allocation Module

This module contains functions for selecting parents and allocating matings
based on various criteria and optimization strategies.
"""

from .selectors import select_by_truncation, select_by_index
from .ocs import optimal_contribution_selection_qp
from .mate_allocation import (
    random_mate_allocation,
    allocate_mates_min_kinship,
    allocate_mates_max_criterion,
    allocate_mates_simulated_annealing
)
from .mc import select_min_coancestry

__all__ = [
    "select_by_truncation",
    "select_by_index",
    "optimal_contribution_selection_qp",
    "random_mate_allocation",
    "allocate_mates_min_kinship",
    "allocate_mates_max_criterion",
    "allocate_mates_simulated_annealing",
    "select_min_coancestry",
]
