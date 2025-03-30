# src/genomic_mating/simulation/progeny.py
"""Functions for simulating progeny genotypes."""

import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Optional # Add Optional

def _haldane_map_function(distance_cm: float) -> float:
    """Converts genetic distance (cM) to recombination frequency using Haldane's function."""
    # Convert cM to Morgans
    distance_m = distance_cm / 100.0
    # Calculate recombination frequency r = 0.5 * (1 - exp(-2d))
    # Clamp distance_m to avoid potential overflow with large distances
    distance_m = min(distance_m, 10.0) # Limit to 10 Morgans (r approaches 0.5)
    r = 0.5 * (1.0 - np.exp(-2.0 * distance_m))
    return r

def _simulate_gamete(
    parent_genotype: np.ndarray,
    marker_ids: np.ndarray,
    genetic_map: Optional[pd.DataFrame] = None
) -> np.ndarray:
    """
    Simulates a single gamete from a diploid parent genotype (0, 1, 2).

    If genetic_map is provided, simulates recombination based on map distances
    between heterozygous loci within each chromosome. Otherwise, assumes unlinked loci.

    Args:
        parent_genotype (np.ndarray): 1D array of parental genotypes (0, 1, 2) for each marker.
        marker_ids (np.ndarray): 1D array of marker IDs corresponding to parent_genotype.
        genetic_map (Optional[pd.DataFrame]): DataFrame with marker map info ('chr', 'pos_cm'),
                                               indexed by marker ID. If None, assumes free recombination.

    Returns:
        np.ndarray: 1D array representing the gamete's alleles (0 or 1) for each marker.
    """
    n_markers = len(parent_genotype)
    gamete = np.zeros(n_markers, dtype=int)

    # Assign alleles for homozygous dominant markers
    hom_dom_indices = np.where(parent_genotype == 2)[0]
    gamete[hom_dom_indices] = 1

    # Get indices of heterozygous markers
    het_indices_all = np.where(parent_genotype == 1)[0]
    if len(het_indices_all) == 0:
        return gamete # No heterozygous markers, gamete is determined

    # --- Handle Recombination if map is provided ---
    if genetic_map is not None:
        # Align map with the parent's markers
        try:
            # Ensure map index is string if marker_ids are strings
            if marker_ids.dtype.kind in ['U', 'S', 'O']:
                 genetic_map.index = genetic_map.index.astype(str)
            map_aligned = genetic_map.reindex(marker_ids)
            # Keep only markers present in both map and genotype array
            map_aligned = map_aligned.dropna(subset=['chr', 'pos_cm'])
            # Get original indices of markers that are in the aligned map
            markers_in_map_indices = [i for i, mid in enumerate(marker_ids) if mid in map_aligned.index]
        except KeyError:
             raise ValueError("Genetic map must be indexed by MarkerID.")
        except Exception as e:
             raise ValueError(f"Error processing genetic map: {e}")


        processed_het_indices = set() # Keep track of hets processed via map

        # Group markers by chromosome based on the aligned map
        for chrom, group in map_aligned.groupby('chr'):
            # Get original indices of heterozygous markers on this chromosome
            chrom_marker_ids = group.index
            parent_indices_on_chrom = [i for i, mid in enumerate(marker_ids) if mid in chrom_marker_ids]
            het_indices_on_chrom_unsorted = np.intersect1d(het_indices_all, parent_indices_on_chrom)

            if len(het_indices_on_chrom_unsorted) == 0:
                continue # No heterozygous markers on this chromosome

            # Sort these heterozygous markers by map position
            het_marker_ids_on_chrom = marker_ids[het_indices_on_chrom_unsorted]
            # Use the already aligned and filtered map 'group' for positions
            het_map_positions = group.loc[het_marker_ids_on_chrom, 'pos_cm'].values
            sorted_map_indices = np.argsort(het_map_positions) # Indices relative to het_marker_ids_on_chrom

            sorted_het_indices = het_indices_on_chrom_unsorted[sorted_map_indices] # Original indices, sorted by map pos
            sorted_het_positions = het_map_positions[sorted_map_indices]

            # Simulate gamete haplotype for this chromosome
            # Assume random starting phase (allele 0 or 1 for the first het marker)
            current_allele = np.random.randint(0, 2)
            gamete[sorted_het_indices[0]] = current_allele
            processed_het_indices.add(sorted_het_indices[0])

            # Iterate through subsequent heterozygous markers on the chromosome
            for k in range(len(sorted_het_indices) - 1):
                idx1 = sorted_het_indices[k]
                idx2 = sorted_het_indices[k+1]
                pos1 = sorted_het_positions[k]
                pos2 = sorted_het_positions[k+1]

                # Calculate recombination frequency
                distance = abs(pos2 - pos1)
                # Ensure distance is non-negative before passing to map function
                if distance < 0:
                    # This shouldn't happen if positions are sorted, but as a safeguard
                    distance = 0.0
                recomb_freq = _haldane_map_function(distance)

                # Simulate recombination event
                if np.random.rand() < recomb_freq:
                    current_allele = 1 - current_allele # Switch phase

                gamete[idx2] = current_allele
                processed_het_indices.add(idx2)

        # Handle heterozygous markers not found in the map (independent assortment)
        unprocessed_het_indices = np.setdiff1d(het_indices_all, list(processed_het_indices))
        if len(unprocessed_het_indices) > 0:
             gamete[unprocessed_het_indices] = np.random.randint(0, 2, size=len(unprocessed_het_indices))

    # --- Handle Independent Assortment (no map provided) ---
    else:
        # If no map, simulate all heterozygous loci independently
        gamete[het_indices_all] = np.random.randint(0, 2, size=len(het_indices_all))

    return gamete

def generate_progeny_genotypes(
    parental_markers: pd.DataFrame,
    mating_plan: List[Tuple[str, str]],
    n_progeny: int,
    generation_prefix: str = "G",
    genetic_map: Optional[pd.DataFrame] = None # Add genetic_map parameter
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generates progeny genotypes and pedigree based on a mating plan.

    Simulates meiosis, optionally using a genetic map for recombination,
    and combines gametes.

    Args:
        parental_markers (pd.DataFrame): DataFrame containing parental genotypes
                                         (coded 0, 1, 2), indexed by parent ID,
                                         with markers as columns.
        mating_plan (List[Tuple[str, str]]): List of tuples representing crosses
                                             (sire_id, dam_id).
        n_progeny (int): Number of progeny to generate per cross.
        generation_prefix (str, optional): Prefix for progeny IDs (e.g., "G1").
                                           Defaults to "G".
        genetic_map (Optional[pd.DataFrame]): DataFrame with marker map info ('chr', 'pos_cm'),
                                               indexed by marker ID. If None, assumes free recombination.
                                               Defaults to None.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: A tuple containing:
            - progeny_genotypes (pd.DataFrame): DataFrame of progeny genotypes (0, 1, 2),
                                                indexed by progeny ID.
            - progeny_pedigree (pd.DataFrame): DataFrame with pedigree info
                                               ('Progeny', 'Sire', 'Dam') for the progeny.

    Raises:
        TypeError: If inputs have incorrect types.
        ValueError: If n_progeny is non-positive or mating_plan is empty, or genetic_map format is wrong.
        KeyError: If a parent in mating_plan is not found in parental_markers.
    """
    if not isinstance(parental_markers, pd.DataFrame):
        raise TypeError("Input 'parental_markers' must be a pandas DataFrame.")
    if not isinstance(mating_plan, list):
        raise TypeError("Input 'mating_plan' must be a list.")
    if not isinstance(n_progeny, int) or n_progeny <= 0:
        raise ValueError("'n_progeny' must be a positive integer.")
    if genetic_map is not None:
         if not isinstance(genetic_map, pd.DataFrame):
              raise TypeError("'genetic_map' must be a pandas DataFrame or None.")
         if not all(col in genetic_map.columns for col in ['chr', 'pos_cm']):
              raise ValueError("Genetic map must contain 'chr' and 'pos_cm' columns.")
         if not pd.api.types.is_numeric_dtype(genetic_map['pos_cm']):
              raise ValueError("'pos_cm' column in genetic map must be numeric.")
         # Check if index is named 'MarkerID' or is the default index
         if genetic_map.index.name != 'MarkerID' and not isinstance(genetic_map.index, pd.RangeIndex):
              # Allow default RangeIndex if map wasn't read with set_index
              # but prefer named index for clarity
              warnings.warn("Genetic map index is not named 'MarkerID'. Ensure it contains marker IDs.", UserWarning)


    if not mating_plan:
        # Return empty DataFrames if no crosses are planned
        return pd.DataFrame(columns=parental_markers.columns), pd.DataFrame(columns=['Progeny', 'Sire', 'Dam'])

    progeny_data: Dict[str, np.ndarray] = {}
    pedigree_data: List[Dict[str, str]] = []
    marker_ids_array = parental_markers.columns.to_numpy() # Get marker IDs as numpy array
    marker_names = parental_markers.columns.tolist() # Keep list for DataFrame creation
    n_markers = len(marker_names)

    missing_parents = set()

    for cross_idx, (sire_id, dam_id) in enumerate(mating_plan):
        # Check if parents exist and get genotypes
        try:
            sire_geno = parental_markers.loc[sire_id].values
        except KeyError:
            missing_parents.add(sire_id)
            continue
        try:
            dam_geno = parental_markers.loc[dam_id].values
        except KeyError:
            missing_parents.add(dam_id)
            continue

        for prog_idx in range(n_progeny):
            # Simulate gametes, passing marker IDs and map
            sire_gamete = _simulate_gamete(sire_geno, marker_ids_array, genetic_map)
            dam_gamete = _simulate_gamete(dam_geno, marker_ids_array, genetic_map)

            # Combine gametes to form progeny genotype (0, 1, or 2)
            progeny_geno = sire_gamete + dam_gamete

            # Store results
            progeny_id = f"{generation_prefix}_C{cross_idx+1}_P{prog_idx+1}"
            progeny_data[progeny_id] = progeny_geno
            pedigree_data.append({'Progeny': progeny_id, 'Sire': sire_id, 'Dam': dam_id})

    if missing_parents:
        raise KeyError(f"Parents not found in parental_markers: {', '.join(sorted(list(missing_parents)))}")

    # Create DataFrames
    progeny_genotypes_df = pd.DataFrame.from_dict(progeny_data, orient='index', columns=marker_names)
    progeny_pedigree_df = pd.DataFrame(pedigree_data)

    return progeny_genotypes_df, progeny_pedigree_df
