# src/genomic_mating/relationship_matrix/__init__.py
"""Module for calculating relationship matrices."""

from .grm import calculate_grm_vanraden1
from .pedigree import calculate_a_matrix

__all__ = ["calculate_grm_vanraden1", "calculate_a_matrix"]
