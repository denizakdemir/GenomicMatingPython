# src/genomic_mating/selection/mc.py
"""Functions for Minimum Coancestry (MC) selection."""

import numpy as np
import pandas as pd
from typing import List

def _calculate_avg_kinship(ids: List[str], kinship_matrix: pd.DataFrame) -> float:
    """Helper to calculate average kinship for a subset of individuals."""
    if not ids:
        return 0.0
    subset_kinship = kinship_matrix.loc[ids, ids].values
    n = len(ids)
    if n <= 1:
        return 0.0 # Avg kinship is 0 for one or zero individuals
    # Sum off-diagonal elements and divide by n*(n-1)
    # Ensure we handle potential non-numeric if input is bad, though unlikely here
    try:
        diag_sum = np.sum(np.diag(subset_kinship))
        total_sum = np.sum(subset_kinship)
        off_diag_sum = total_sum - diag_sum
        avg_k = off_diag_sum / (n * (n - 1))
    except Exception:
        # Fallback or raise error if calculation fails
        avg_k = np.nan # Indicate failure
    return avg_k

def select_min_coancestry(kinship: pd.DataFrame, n_select: int) -> List[str]:
    """
    Selects a subset of individuals that minimizes average coancestry (kinship).

    Uses a greedy removal heuristic: iteratively removes the individual whose
    removal results in the lowest average kinship among the remaining set,
    until 'n_select' individuals remain.

    Args:
        kinship (pd.DataFrame): DataFrame containing the kinship matrix, indexed
                                by individual ID.
        n_select (int): The desired number of individuals to select.

    Returns:
        List[str]: A list of the selected individual IDs.

    Raises:
        TypeError: If inputs have incorrect types.
        ValueError: If n_select is invalid (e.g., negative, larger than population).
    """
    if not isinstance(kinship, pd.DataFrame):
        raise TypeError("Input 'kinship' must be a pandas DataFrame.")
    if not isinstance(n_select, int):
        raise TypeError("'n_select' must be an integer.")

    n_total = kinship.shape[0]
    if n_select < 0 or n_select > n_total:
        raise ValueError(f"'n_select' ({n_select}) must be between 0 and the total number of individuals ({n_total}).")

    if n_select == n_total:
        return kinship.index.tolist() # Select all
    if n_select == 0:
        return [] # Select none

    current_selection = kinship.index.tolist()
    n_remove = n_total - n_select

    for _ in range(n_remove):
        best_individual_to_remove = None
        lowest_avg_kinship_after_removal = float('inf')

        # Evaluate removing each individual currently in the set
        for ind_to_remove in current_selection:
            temp_set = [ind for ind in current_selection if ind != ind_to_remove]
            avg_kinship_after_removal = _calculate_avg_kinship(temp_set, kinship)

            if avg_kinship_after_removal < lowest_avg_kinship_after_removal:
                lowest_avg_kinship_after_removal = avg_kinship_after_removal
                best_individual_to_remove = ind_to_remove
            # Handle ties? Current implementation picks the first one found.

        # Remove the chosen individual
        if best_individual_to_remove is not None:
            current_selection.remove(best_individual_to_remove)
        else:
            # Should not happen if n_remove > 0 and n_total > 1
            raise RuntimeError("Failed to find an individual to remove during greedy selection.")

    return current_selection
