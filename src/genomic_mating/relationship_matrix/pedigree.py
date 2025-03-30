# src/genomic_mating/relationship_matrix/pedigree.py
"""Functions for calculating pedigree-based relationship matrices."""

import pandas as pd
import numpy as np

def calculate_a_matrix(pedigree: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates the Additive Relationship Matrix (A matrix) from a pedigree.

    Uses the tabular method for efficient calculation, handling missing parents
    and potential loops (inbreeding).

    Args:
        pedigree (pd.DataFrame): DataFrame with pedigree information.
            Must contain columns 'Progeny', 'Sire', 'Dam'.
            IDs should be consistent (e.g., strings).
            Unknown parents should be represented as None or np.nan.

    Returns:
        pd.DataFrame: The calculated A matrix, indexed by individual IDs.

    Raises:
        ValueError: If required columns are missing or pedigree is invalid.
        TypeError: If input is not a pandas DataFrame.
    """
    if not isinstance(pedigree, pd.DataFrame):
        raise TypeError("Input 'pedigree' must be a pandas DataFrame.")
    if not all(col in pedigree.columns for col in ['Progeny', 'Sire', 'Dam']):
        raise ValueError("Pedigree DataFrame must contain 'Progeny', 'Sire', 'Dam' columns.")

    # Ensure consistent handling of missing parents (use None)
    # --- Data Cleaning and ID Preparation ---
    ped = pedigree.copy()
    # Convert all IDs to string for consistency
    ped['Progeny'] = ped['Progeny'].astype(str)
    ped['Sire'] = ped['Sire'].astype(str)
    ped['Dam'] = ped['Dam'].astype(str)
    # Standardize missing parent representation to None
    missing_vals = {'nan', '0', 'None', ''}
    ped['Sire'] = ped['Sire'].replace(missing_vals, None)
    ped['Dam'] = ped['Dam'].replace(missing_vals, None)

    # --- Determine Order and Map IDs ---
    # Get all unique individuals involved
    progeny_ids = list(ped['Progeny'].unique()) # Keep order from pedigree
    sire_ids = set(ped['Sire'].dropna().unique())
    dam_ids = set(ped['Dam'].dropna().unique())
    all_ids_set = set(progeny_ids) | sire_ids | dam_ids

    # Use the order from the Progeny column, prepend sorted founders
    # Founders are individuals appearing as parents but not progeny
    founders = sorted(list((sire_ids | dam_ids) - set(progeny_ids)))
    # The final order for processing: sorted founders + progeny in their original order
    ordered_individuals = founders + progeny_ids
    n = len(ordered_individuals)

    if n == 0:
        return pd.DataFrame() # Return empty DataFrame if no valid individuals

    # Create mapping from ID to index for processing
    id_map = {ind_id: i for i, ind_id in enumerate(ordered_individuals)}

    # --- Tabular Method Calculation ---
    A = np.zeros((n, n), dtype=float)

    for i in range(n):
        ind_id = ordered_individuals[i]
        # Find the row for the current individual in the original pedigree
        row = ped[ped['Progeny'] == ind_id]

        # Handle founders (individuals not in Progeny column)
        if row.empty:
             sire_id = None
             dam_id = None
        else:
            sire_id = row['Sire'].iloc[0] # Already replaced missing with None
            dam_id = row['Dam'].iloc[0] # Already replaced missing with None

        # Get parent indices based on the processing order map
        sire_idx = id_map.get(sire_id) # None if sire is unknown or not in map
        dam_idx = id_map.get(dam_id)   # None if dam is unknown or not in map

        # Check if parents were processed earlier (indices should be < i)
        # This check helps catch pedigree ordering issues if the assumption fails
        if sire_idx is not None and sire_idx >= i:
             raise ValueError(f"Pedigree order error: Sire {sire_id} of {ind_id} (index {sire_idx}) appears at or after individual (index {i}). Check pedigree sorting.")
        if dam_idx is not None and dam_idx >= i:
             raise ValueError(f"Pedigree order error: Dam {dam_id} of {ind_id} (index {dam_idx}) appears at or after individual (index {i}). Check pedigree sorting.")

        # Calculate relationships with individuals processed earlier (j < i)
        for j in range(i):
            # Relationship A_ij = 0.5 * (A_j,sire + A_j,dam)
            parent1_rel = A[j, sire_idx] if sire_idx is not None else 0.0
            parent2_rel = A[j, dam_idx] if dam_idx is not None else 0.0
            A[i, j] = 0.5 * (parent1_rel + parent2_rel)
            A[j, i] = A[i, j] # Matrix is symmetric

        # Calculate diagonal element (1 + F_i)
        if sire_idx is not None and dam_idx is not None:
            # Inbreeding coefficient F_i = 0.5 * A_sd
            # Use min/max to access lower/upper triangle consistently as A is symmetric
            # and A[idx1, idx2] would have been computed since idx1 < i and idx2 < i
            idx1, idx2 = min(sire_idx, dam_idx), max(sire_idx, dam_idx)
            inbreeding_coeff = 0.5 * A[idx1, idx2] # Access relationship between parents
            A[i, i] = 1.0 + inbreeding_coeff
        else:
            # Founder or one parent unknown -> Inbreeding = 0
            A[i, i] = 1.0

    # --- Final DataFrame Creation ---
    # Create DataFrame using the processing order
    a_matrix_df_ordered = pd.DataFrame(A, index=ordered_individuals, columns=ordered_individuals)

    # Reindex to a standard sorted order for consistent output and comparison
    final_sorted_ids = sorted(list(all_ids_set))
    a_matrix_df_final = a_matrix_df_ordered.reindex(index=final_sorted_ids, columns=final_sorted_ids)

    return a_matrix_df_final
