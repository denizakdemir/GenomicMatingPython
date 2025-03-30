# src/genomic_mating/selection/selectors.py
"""Functions for selecting individuals based on criteria."""

import pandas as pd
import numpy as np
import math
from typing import List, Optional, Union

def select_by_truncation(
    gebvs: pd.Series,
    n_select: Optional[int] = None,
    fraction_select: Optional[float] = None
) -> List[str]:
    """
    Selects individuals based on truncation selection using their GEBVs.

    Individuals are ranked by GEBV in descending order, and the top 'n_select'
    or top 'fraction_select' are chosen.

    Args:
        gebvs (pd.Series): Series containing GEBVs, indexed by individual ID.
        n_select (Optional[int]): The absolute number of top individuals to select.
        fraction_select (Optional[float]): The fraction of top individuals to select
                                           (e.g., 0.1 for top 10%).

    Returns:
        List[str]: A list of the selected individual IDs, ordered by GEBV rank.

    Raises:
        TypeError: If gebvs is not a pandas Series or inputs have wrong types.
        ValueError: If neither or both of n_select/fraction_select are provided,
                    or if their values are invalid (e.g., negative, fraction > 1).
    """
    if not isinstance(gebvs, pd.Series):
        raise TypeError("Input 'gebvs' must be a pandas Series.")

    # Validate selection criteria
    if n_select is not None and fraction_select is not None:
        raise ValueError("Only one of 'n_select' or 'fraction_select' can be provided.")
    if n_select is None and fraction_select is None:
        raise ValueError("Either 'n_select' or 'fraction_select' must be provided.")

    n_total = len(gebvs)
    num_to_select = 0

    if n_select is not None:
        if not isinstance(n_select, int):
             raise TypeError("'n_select' must be an integer.")
        if n_select < 0:
            raise ValueError("'n_select' must be a non-negative integer.")
        num_to_select = min(n_select, n_total) # Cannot select more than available
    elif fraction_select is not None:
        if not isinstance(fraction_select, (int, float)):
             raise TypeError("'fraction_select' must be numeric.")
        if not (0.0 <= fraction_select <= 1.0):
            raise ValueError("'fraction_select' must be between 0 and 1 (inclusive).")
        num_to_select = math.ceil(n_total * fraction_select) # Round up

    if num_to_select == 0:
        return []

    # Sort individuals by GEBV in descending order
    sorted_gebvs = gebvs.sort_values(ascending=False)

    # Select the top individuals
    selected_ids = sorted_gebvs.index[:num_to_select].tolist()

    return selected_ids


def select_by_index(
    gebv_df: pd.DataFrame,
    weights: pd.Series,
    n_select: Optional[int] = None,
    fraction_select: Optional[float] = None
) -> List[str]:
    """
    Selects individuals based on a weighted linear index of their GEBVs.

    Calculates Index = sum(weight_i * GEBV_i) for each individual across traits,
    ranks individuals by index value in descending order, and selects the top
    'n_select' or top 'fraction_select'.

    Args:
        gebv_df (pd.DataFrame): DataFrame containing GEBVs for multiple traits (columns)
                                for each individual (rows), indexed by individual ID.
        weights (pd.Series): Series containing the economic weight for each trait,
                             indexed by trait name (must match columns in gebv_df).
        n_select (Optional[int]): The absolute number of top individuals to select.
        fraction_select (Optional[float]): The fraction of top individuals to select.

    Returns:
        List[str]: A list of the selected individual IDs, ordered by index rank.

    Raises:
        TypeError: If inputs have incorrect types.
        ValueError: If neither or both of n_select/fraction_select are provided,
                    if their values are invalid, or if traits in weights do not
                    match columns in gebv_df.
    """
    if not isinstance(gebv_df, pd.DataFrame):
        raise TypeError("Input 'gebv_df' must be a pandas DataFrame.")
    if not isinstance(weights, pd.Series):
        raise TypeError("Input 'weights' must be a pandas Series.")

    # Align traits between GEBVs and weights
    common_traits = gebv_df.columns.intersection(weights.index)
    if len(common_traits) == 0:
        raise ValueError("No common traits found between GEBV columns and weights index.")
    if len(common_traits) != len(weights):
        print(f"Warning: Not all weights used. Using weights for traits: {', '.join(common_traits)}")
    if len(common_traits) != len(gebv_df.columns):
         print(f"Warning: Not all GEBV traits have weights. Using GEBVs for traits: {', '.join(common_traits)}")

    gebv_aligned = gebv_df[common_traits]
    weights_aligned = weights.loc[common_traits]

    # Calculate index values: Index = GEBV_matrix * weights_vector
    index_values = gebv_aligned.dot(weights_aligned)
    index_values.name = "IndexValue" # Give the resulting Series a name

    # Use the existing truncation selection function on the calculated index
    # Pass through n_select or fraction_select
    selected_ids = select_by_truncation(
        gebvs=index_values,
        n_select=n_select,
        fraction_select=fraction_select
    )

    return selected_ids
