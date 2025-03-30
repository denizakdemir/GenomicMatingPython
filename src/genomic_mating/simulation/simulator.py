# src/genomic_mating/simulation/simulator.py
"""Functions for simulating breeding cycles."""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Any, Tuple # Import Tuple

# Import selection and allocation functions
from ..selection.selectors import select_by_truncation, select_by_index
from ..selection.ocs import optimal_contribution_selection_qp
from ..selection.mate_allocation import random_mate_allocation, allocate_mates_min_kinship

# Import progeny generation function
from .progeny import generate_progeny_genotypes

def simulate_generation(
    generation: int,
    current_gebvs: pd.Series,
    current_kinship: pd.DataFrame,
    selection_method: str,
    mating_strategy: str,
    n_select: Optional[int] = None,
    fraction_select: Optional[float] = None,
    n_crosses: int = 0,
    progeny_per_cross: int = 1,
    allow_selfing: bool = False,
    max_crosses_per_parent: Optional[int] = None,
    max_avg_kinship: Optional[float] = None, # For OCS
    selection_weights: Optional[pd.Series] = None, # For index selection
    parental_markers: Optional[pd.DataFrame] = None, # For progeny simulation
    marker_effects: Optional[pd.Series] = None, # For progeny GEBV calculation
    **kwargs # Allow for future parameters
) -> Dict[str, Any]:
    """
    Simulates a single generation of selection and mating.

    Orchestrates selection, mate allocation, and (placeholder) progeny generation.

    Args:
        generation (int): The current generation number (e.g., 0 for the initial pop).
        current_gebvs (pd.Series or pd.DataFrame): GEBVs for the current population.
                                                   If DataFrame, assumes index selection.
        current_kinship (pd.DataFrame): Kinship matrix for the current population.
        selection_method (str): Method for selecting parents ('truncation', 'index', 'ocs').
        mating_strategy (str): Method for allocating mates ('random', 'min_kinship').
        n_select (Optional[int]): Number of parents to select (for truncation/index).
        fraction_select (Optional[float]): Fraction of parents to select (for truncation/index).
        n_crosses (int): Number of crosses to generate.
        progeny_per_cross (int): Number of progeny to generate per cross.
        allow_selfing (bool): Whether selfing is allowed in random mating.
        max_crosses_per_parent (Optional[int]): Max crosses per parent for min_kinship.
        max_avg_kinship (Optional[float]): Max average kinship constraint for OCS.
        selection_weights (Optional[pd.Series]): Weights for index selection.
        parental_markers (Optional[pd.DataFrame]): Parental marker genotypes (0,1,2).
                                                   Required if marker_effects are provided
                                                   or for future genotype simulation.
        marker_effects (Optional[pd.Series]): Marker effect estimates. If provided,
                                              progeny GEBVs are calculated as M_prog * effects.
        **kwargs: Additional arguments for future extensions.

    Returns:
        Dict[str, Any]: A dictionary containing information about the next generation,
                        including 'progeny_ids', 'mating_plan', 'selected_parents',
                        'next_gen_gebvs', 'next_gen_kinship' (placeholder).

    Raises:
        ValueError: If invalid selection/mating methods or parameters are provided.
    """

    selected_parents: List[str] = []
    contributions: Optional[pd.Series] = None

    # --- 1. Selection ---
    if selection_method == 'truncation':
        if not isinstance(current_gebvs, pd.Series):
             raise TypeError("GEBVs must be a Series for truncation selection.")
        selected_parents = select_by_truncation(
            gebvs=current_gebvs,
            n_select=n_select,
            fraction_select=fraction_select
        )
    elif selection_method == 'index':
         if not isinstance(current_gebvs, pd.DataFrame):
              raise TypeError("GEBVs must be a DataFrame for index selection.")
         if selection_weights is None:
              raise ValueError("Weights must be provided for index selection.")
         selected_parents = select_by_index(
              gebv_df=current_gebvs,
              weights=selection_weights,
              n_select=n_select,
              fraction_select=fraction_select
         )
    elif selection_method == 'ocs':
        if not isinstance(current_gebvs, pd.Series):
             raise TypeError("GEBVs must be a Series for OCS.")
        if max_avg_kinship is None:
            raise ValueError("max_avg_kinship must be provided for OCS.")
        try:
            contributions = optimal_contribution_selection_qp(
                gebvs_or_index_values=current_gebvs, # Correct argument name
                kinship=current_kinship,
                max_avg_kinship=max_avg_kinship,
                # Pass weights=None explicitly if current_gebvs is a Series
                weights=None,
                # max_c can be passed via kwargs if needed later
            )
            # Select parents with non-zero contributions
            selected_parents = contributions[contributions > 1e-8].index.tolist()
            if not selected_parents:
                 raise ValueError("OCS resulted in no parents selected.")
        except ImportError:
             raise ImportError("OCS requires scipy.optimize to be installed.")
        except Exception as e:
             raise RuntimeError(f"OCS failed: {e}")
    else:
        raise ValueError(f"Unknown selection_method: {selection_method}")

    if not selected_parents:
         print(f"Warning: No parents selected in generation {generation}.")
         return { # Return empty structure if no parents selected
              'progeny_ids': [],
              'mating_plan': [],
              'selected_parents': [],
              'next_gen_gebvs': pd.Series(dtype=float),
              'next_gen_kinship': pd.DataFrame()
         }

    # --- 2. Mate Allocation ---
    mating_plan: List[Tuple[str, str]] = []
    if n_crosses > 0:
        if mating_strategy == 'random':
            # Random mating needs contributions. If OCS wasn't used, assume equal contrib.
            if contributions is None:
                contrib_values = np.ones(len(selected_parents)) / len(selected_parents)
                contributions = pd.Series(contrib_values, index=selected_parents)

            mating_plan = random_mate_allocation(
                contributions=contributions.loc[selected_parents], # Ensure only selected used
                n_crosses=n_crosses,
                allow_selfing=allow_selfing
            )
        elif mating_strategy == 'min_kinship':
             mating_plan = allocate_mates_min_kinship(
                  selected_parents=selected_parents,
                  kinship=current_kinship, # Pass full kinship
                  n_crosses=n_crosses,
                  max_crosses_per_parent=max_crosses_per_parent
             )
        else:
            raise ValueError(f"Unknown mating_strategy: {mating_strategy}")

    # --- 3. Progeny Generation ---
    progeny_ids = []
    next_gen_gebvs = pd.Series(dtype=float) # Initialize empty series
    progeny_pedigree = pd.DataFrame(columns=['Progeny', 'Sire', 'Dam']) # Initialize empty DF

    if mating_plan and progeny_per_cross > 0:
        if parental_markers is None:
            print("Warning: Parental markers not provided. Cannot simulate progeny genotypes or GEBVs based on markers.")
            # Fallback: Generate IDs and placeholder MPV GEBVs
            next_gen_gebvs_dict = {}
            pedigree_data = []
            for i, (p1, p2) in enumerate(mating_plan):
                 for j in range(progeny_per_cross):
                    prog_id = f"G{generation+1}_C{i+1}_P{j+1}"
                    progeny_ids.append(prog_id)
                    pedigree_data.append({'Progeny': prog_id, 'Sire': p1, 'Dam': p2})
                    gebv_series = current_gebvs if isinstance(current_gebvs, pd.Series) else current_gebvs.iloc[:, 0]
                    mpv = 0.5 * (gebv_series.get(p1, 0) + gebv_series.get(p2, 0))
                    next_gen_gebvs_dict[prog_id] = mpv
            next_gen_gebvs = pd.Series(next_gen_gebvs_dict, name=current_gebvs.name if isinstance(current_gebvs, pd.Series) else "GEBV")
            progeny_pedigree = pd.DataFrame(pedigree_data)

        else:
            # Generate progeny genotypes
            progeny_genotypes_df, progeny_pedigree = generate_progeny_genotypes(
                parental_markers=parental_markers,
                mating_plan=mating_plan,
                n_progeny=progeny_per_cross,
                generation_prefix=f"G{generation+1}"
            )
            progeny_ids = progeny_genotypes_df.index.tolist()

            # Calculate progeny GEBVs if marker effects are given
            if marker_effects is not None:
                 # Align marker effects and progeny genotypes
                 common_markers = progeny_genotypes_df.columns.intersection(marker_effects.index)
                 if len(common_markers) == 0:
                      raise ValueError("No common markers between progeny genotypes and marker effects.")
                 progeny_markers_aligned = progeny_genotypes_df[common_markers]
                 effects_aligned = marker_effects.loc[common_markers]
                 # Calculate GEBV = M_prog * a
                 next_gen_gebvs = progeny_markers_aligned.dot(effects_aligned)
                 next_gen_gebvs.name = "GEBV_Simulated" # Or derive from effects name
            else:
                 # Fallback if no marker effects: Use MPV placeholder
                 print("Warning: Marker effects not provided. Using MPV as placeholder for progeny GEBVs.")
                 next_gen_gebvs_dict = {}
                 gebv_series = current_gebvs if isinstance(current_gebvs, pd.Series) else current_gebvs.iloc[:, 0]
                 for prog_id, row in progeny_pedigree.iterrows(): # Use pedigree generated by generate_progeny_genotypes
                     p1 = row['Sire']
                     p2 = row['Dam']
                     mpv = 0.5 * (gebv_series.get(p1, 0) + gebv_series.get(p2, 0))
                     next_gen_gebvs_dict[prog_id] = mpv
                 next_gen_gebvs = pd.Series(next_gen_gebvs_dict, name=current_gebvs.name if isinstance(current_gebvs, pd.Series) else "GEBV")

    # --- 4. Calculate Next Generation Kinship ---
    next_gen_kinship = pd.DataFrame() # Initialize empty
    if not progeny_pedigree.empty:
        n_prog = len(progeny_ids)
        prog_kinship_matrix = np.zeros((n_prog, n_prog))
        id_to_idx = {pid: i for i, pid in enumerate(progeny_ids)}

        # Combine parental and progeny kinship for lookups
        # Ensure current_kinship includes all parents listed in progeny_pedigree
        all_parents_in_ped = set(progeny_pedigree['Sire']) | set(progeny_pedigree['Dam'])
        combined_kinship = current_kinship.copy() # Start with parental kinship

        for i in range(n_prog):
            prog_i_id = progeny_pedigree.iloc[i]['Progeny']
            sire_i = progeny_pedigree.iloc[i]['Sire']
            dam_i = progeny_pedigree.iloc[i]['Dam']

            # Calculate diagonal element f_ii = 0.5 * (1 + f_sd)
            f_sd = combined_kinship.loc[sire_i, dam_i] if sire_i in combined_kinship.index and dam_i in combined_kinship.columns else 0.0
            prog_kinship_matrix[i, i] = 0.5 * (1.0 + f_sd)

            # Calculate off-diagonal elements f_ij for j < i
            for j in range(i):
                prog_j_id = progeny_pedigree.iloc[j]['Progeny']
                sire_j = progeny_pedigree.iloc[j]['Sire']
                dam_j = progeny_pedigree.iloc[j]['Dam']

                # Look up parent-parent kinships from the combined matrix
                f_si_sj = combined_kinship.loc[sire_i, sire_j] if sire_i in combined_kinship.index and sire_j in combined_kinship.columns else 0.0
                f_si_dj = combined_kinship.loc[sire_i, dam_j]  if sire_i in combined_kinship.index and dam_j  in combined_kinship.columns else 0.0
                f_di_sj = combined_kinship.loc[dam_i, sire_j]  if dam_i  in combined_kinship.index and sire_j in combined_kinship.columns else 0.0
                f_di_dj = combined_kinship.loc[dam_i, dam_j]  if dam_i  in combined_kinship.index and dam_j  in combined_kinship.columns else 0.0

                f_ij = 0.25 * (f_si_sj + f_si_dj + f_di_sj + f_di_dj)
                prog_kinship_matrix[i, j] = f_ij
                prog_kinship_matrix[j, i] = f_ij # Symmetric

        next_gen_kinship = pd.DataFrame(prog_kinship_matrix, index=progeny_ids, columns=progeny_ids)

    # --- 5. Calculate Summary Statistics ---
    mean_gebv = next_gen_gebvs.mean() if not next_gen_gebvs.empty else np.nan
    # Calculate mean kinship (including diagonal/inbreeding)
    mean_kinship = np.mean(next_gen_kinship.values) if not next_gen_kinship.empty else np.nan

    return {
        'progeny_ids': progeny_ids,
        'mating_plan': mating_plan,
        'selected_parents': selected_parents,
        'next_gen_gebvs': next_gen_gebvs,
        'next_gen_kinship': next_gen_kinship,
        'mean_gebv': mean_gebv, # Add mean GEBV
        'mean_kinship': mean_kinship # Add mean kinship
    }


def run_simulation(
    n_generations: int,
    initial_gebvs: pd.Series,
    initial_kinship: pd.DataFrame,
    simulation_params: Dict[str, Any]
) -> Tuple[List[Dict[str, Any]], pd.DataFrame]: # Return history and summary DataFrame
    """
    Runs a breeding simulation for a specified number of generations.

    Iteratively calls simulate_generation, passing the outputs (GEBVs, kinship)
    from one generation as inputs to the next.

    Args:
        n_generations (int): The total number of generations to simulate.
        initial_gebvs (pd.Series): GEBVs of the base population (Generation 0).
        initial_kinship (pd.DataFrame): Kinship matrix of the base population.
        simulation_params (Dict[str, Any]): Dictionary containing parameters for
                                             simulate_generation (e.g., selection_method,
                                             n_select, mating_strategy, n_crosses, etc.).
                                             Should not include 'generation',
                                             'current_gebvs', or 'current_kinship'.

    Returns:
        List[Dict[str, Any]]: A list where each element is the results dictionary
                              returned by simulate_generation for that generation.
        - summary_df (pd.DataFrame): DataFrame summarizing mean GEBV and mean kinship
                                     across generations (indexed 1 to n_generations).

    Raises:
        ValueError: If n_generations is not positive.
    """
    if not isinstance(n_generations, int) or n_generations <= 0:
        raise ValueError("'n_generations' must be a positive integer.")

    history = []
    summary_data = [] # List to store summary dicts per generation
    current_gebvs = initial_gebvs
    current_kinship = initial_kinship

    for gen in range(n_generations):
        print(f"\nSimulating Generation {gen+1}...") # Basic progress indicator

        # Prepare parameters for the current generation
        gen_params = simulation_params.copy()
        # Special handling if selection method is 'index' and input is DataFrame
        if gen_params.get('selection_method') == 'index' and isinstance(current_gebvs, pd.DataFrame):
             pass # Already a DataFrame
        elif not isinstance(current_gebvs, pd.Series):
             # If not index selection, ensure gebvs is a Series
             # This might need refinement depending on how multi-trait data is handled
             print(f"Warning: GEBVs for generation {gen} are not a Series. Using first column.")
             current_gebvs = current_gebvs.iloc[:, 0]


        gen_results = simulate_generation(
            generation=gen,
            current_gebvs=current_gebvs,
            current_kinship=current_kinship,
            **gen_params
        )
        history.append(gen_results)
        # Store summary stats for this generation
        summary_data.append({
            'Generation': gen + 1,
            'MeanGEBV': gen_results['mean_gebv'],
            'MeanKinship': gen_results['mean_kinship']
        })

        # Prepare for next generation
        current_gebvs = gen_results['next_gen_gebvs']
        current_kinship = gen_results['next_gen_kinship']

        # Stop if population dies out
        if current_gebvs.empty or current_kinship.empty:
             print(f"Warning: Population empty after generation {gen+1}. Stopping simulation.")
             break

    # Create summary DataFrame
    summary_df = pd.DataFrame(summary_data).set_index('Generation')

    return history, summary_df
