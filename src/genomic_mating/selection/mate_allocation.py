# src/genomic_mating/selection/mate_allocation.py
"""Functions for allocating specific mating pairs."""

import warnings # Import warnings
import pandas as pd
import numpy as np
from typing import List, Tuple, Optional # Import Optional
from collections import Counter # Import Counter

def random_mate_allocation(
    contributions: pd.Series,
    n_crosses: int,
    allow_selfing: bool = False
) -> List[Tuple[str, str]]:
    """
    Generates a list of mating pairs by randomly sampling parents based on contributions.

    Parents are chosen independently for sire and dam roles according to their
    contribution probabilities.

    Args:
        contributions (pd.Series): Optimal contributions for each potential parent,
                                   indexed by parent ID. Should sum to 1.
                                   Parents with zero or negligible contribution
                                   will not be selected.
        n_crosses (int): The total number of crosses to generate.
        allow_selfing (bool, optional): If False, pairs where sire == dam are
                                        discarded and resampled until a non-selfed
                                        pair is generated. Defaults to False.

    Returns:
        List[Tuple[str, str]]: A list of generated mating pairs (sire_id, dam_id).

    Raises:
        TypeError: If inputs have incorrect types.
        ValueError: If n_crosses is negative, contributions are invalid (empty,
                    negative, don't sum to 1), or if only one parent has non-zero
                    contribution and selfing is not allowed.
    """
    if not isinstance(contributions, pd.Series):
        raise TypeError("Input 'contributions' must be a pandas Series.")
    if not isinstance(n_crosses, int) or n_crosses < 0:
        raise ValueError("'n_crosses' must be a non-negative integer.")
    if not isinstance(allow_selfing, bool):
        raise TypeError("'allow_selfing' must be a boolean.")

    # Filter parents with positive contributions and normalize
    eligible_parents = contributions[contributions > 1e-9] # Use a small threshold
    if eligible_parents.empty:
        if n_crosses > 0:
            raise ValueError("No parents with positive contributions available to make crosses.")
        else:
            return [] # No crosses requested, no parents needed

    parent_ids = eligible_parents.index.tolist()
    probabilities = eligible_parents.values / eligible_parents.sum() # Normalize to sum to 1

    if not np.isclose(probabilities.sum(), 1.0):
        # This might happen due to floating point issues or invalid input
        raise ValueError("Input contributions do not sum to 1 after filtering.")

    if not allow_selfing and len(parent_ids) < 2 and n_crosses > 0: # Check n_crosses > 0
        raise ValueError("Cannot generate non-selfed crosses with fewer than 2 eligible parents.")

    mating_list = []
    attempts = 0
    max_attempts_multiplier = 10 # Allow more attempts if selfing is disallowed and common

    while len(mating_list) < n_crosses:
        # Sample sire and dam independently based on probabilities
        sire = np.random.choice(parent_ids, p=probabilities)
        dam = np.random.choice(parent_ids, p=probabilities)

        attempts += 1

        if not allow_selfing and sire == dam:
            # If selfing is disallowed and occurred, skip this pair and try again
            # Add a safeguard against infinite loops if probabilities are skewed
            if attempts > n_crosses * max_attempts_multiplier * len(parent_ids): # Make max attempts scale with parents
                 raise RuntimeError(f"Failed to generate {n_crosses} non-selfed pairs after {attempts} attempts. Check contributions and allow_selfing.")
            continue

        mating_list.append((sire, dam))
        # Reset attempts counter after a successful pair generation? No, keep it cumulative.

    return mating_list


def allocate_mates_min_kinship(
    selected_parents: List[str],
    kinship: pd.DataFrame,
    n_crosses: int,
    max_crosses_per_parent: Optional[int] = None
) -> List[Tuple[str, str]]:
    """
    Allocates mating pairs aiming to minimize the average kinship among crosses.

    Uses a greedy approach: generates all possible non-selfed pairs among the
    selected parents, sorts them by kinship, and selects the 'n_crosses' pairs
    with the lowest kinship, subject to optional constraints on the maximum
    number of crosses per parent.

    Args:
        selected_parents (List[str]): A list of IDs for the parents available for mating.
        kinship (pd.DataFrame): DataFrame containing the kinship matrix, indexed
                                by parent ID (must include all selected_parents).
        n_crosses (int): The total number of crosses to generate.
        max_crosses_per_parent (Optional[int]): The maximum number of times any
                                                single parent can appear in the
                                                generated crosses. Defaults to None (no limit).

    Returns:
        List[Tuple[str, str]]: A list of generated mating pairs (parent1_id, parent2_id),
                               sorted by lowest kinship first.

    Raises:
        TypeError: If inputs have incorrect types.
        ValueError: If n_crosses or max_crosses_per_parent are negative/invalid,
                    or if the number of possible pairs is less than n_crosses under
                    the constraints.
        KeyError: If a parent in selected_parents is not found in the kinship matrix.
    """
    if not isinstance(selected_parents, list):
        raise TypeError("Input 'selected_parents' must be a list.")
    if not isinstance(kinship, pd.DataFrame):
        raise TypeError("Input 'kinship' must be a pandas DataFrame.")
    if not isinstance(n_crosses, int) or n_crosses < 0:
        raise ValueError("'n_crosses' must be a non-negative integer.")
    if max_crosses_per_parent is not None and (not isinstance(max_crosses_per_parent, int) or max_crosses_per_parent < 1):
         raise ValueError("'max_crosses_per_parent' must be a positive integer or None.")

    if n_crosses == 0:
        return []

    # Ensure all selected parents are in the kinship matrix
    missing_parents = [p for p in selected_parents if p not in kinship.index or p not in kinship.columns]
    if missing_parents:
        raise KeyError(f"Selected parents not found in kinship matrix: {', '.join(missing_parents)}")

    possible_pairs = []
    # Generate all unique non-selfed pairs
    for i in range(len(selected_parents)):
        for j in range(i + 1, len(selected_parents)):
            p1 = selected_parents[i]
            p2 = selected_parents[j]
            pair_kinship = kinship.loc[p1, p2]
            possible_pairs.append(((p1, p2), pair_kinship))

    if not possible_pairs and n_crosses > 0:
        raise ValueError("Cannot generate pairs; less than 2 parents selected.")

    # Check if enough unique pairs exist before applying constraints
    if max_crosses_per_parent is None and n_crosses > len(possible_pairs):
         raise ValueError(f"Requested {n_crosses} crosses, but only {len(possible_pairs)} unique non-selfed pairs are possible.")

    # Sort pairs by kinship (ascending)
    possible_pairs.sort(key=lambda item: item[1])

    # Select the top n_crosses respecting constraints
    selected_mating_list = []
    parent_usage_count = Counter()
    pairs_considered = 0

    for pair_info in possible_pairs:
        if len(selected_mating_list) >= n_crosses:
            break # Found enough crosses

        pair, _ = pair_info
        p1, p2 = pair

        # Check max_crosses_per_parent constraint if provided
        if max_crosses_per_parent is not None:
            if parent_usage_count[p1] >= max_crosses_per_parent or \
               parent_usage_count[p2] >= max_crosses_per_parent:
                continue # Skip pair if either parent is at its limit

        # Add the pair to the list and update counts
        selected_mating_list.append(pair)
        parent_usage_count[p1] += 1
        parent_usage_count[p2] += 1
        pairs_considered += 1 # Count how many pairs we looked at

    # Check if enough crosses could be formed under the constraints
    if len(selected_mating_list) < n_crosses:
         # This case should ideally only be reached if max_crosses_per_parent prevented finding enough pairs
         # If max_crosses_per_parent was None, the check earlier should have caught it.
         raise ValueError(
             f"Could only generate {len(selected_mating_list)} out of {n_crosses} requested crosses "
             f"due to constraints (max_crosses_per_parent={max_crosses_per_parent})."
         )
         # Removed the warning and return; now raises an error if constraints prevent fulfilling the request.

    return selected_mating_list


# --- Simulated Annealing ---
import random
import math
from tqdm.auto import trange # Import tqdm for progress bar

def allocate_mates_simulated_annealing(
    selected_parents: List[str],
    cross_criterion: pd.Series,
    kinship: pd.DataFrame,
    n_crosses: int,
    objective_func: callable, # User-defined objective function
    initial_temp: float,
    cooling_rate: float,
    n_iterations: int,
    allow_selfing: bool = False,
    max_crosses_per_parent: Optional[int] = None,
    random_seed: Optional[int] = None,
    **obj_func_kwargs # Additional kwargs for the objective function
) -> List[Tuple[str, str]]:
    """
    Allocates mating pairs using Simulated Annealing to optimize a custom objective.

    Args:
        selected_parents (List[str]): IDs of parents available for mating.
        cross_criterion (pd.Series): Criterion values for potential crosses (e.g., UC).
                                     Index format 'P1_x_P2'. Used by default objective.
        kinship (pd.DataFrame): Kinship matrix among parents. Used by default objective.
        n_crosses (int): The exact number of crosses to generate in the mating list.
        objective_func (callable): A function that takes a mating list (List[Tuple[str,str]])
                                   and **obj_func_kwargs, returning a score (higher is better).
        initial_temp (float): Starting temperature for SA.
        cooling_rate (float): Cooling rate (e.g., 0.9 to 0.99). Temperature multiplied by this each step.
        n_iterations (int): Number of iterations to run the SA algorithm.
        allow_selfing (bool, optional): Allow pairs where sire == dam. Defaults to False.
        max_crosses_per_parent (Optional[int]): Max crosses per parent constraint. Defaults to None.
        random_seed (Optional[int]): Seed for reproducibility. Defaults to None.
        **obj_func_kwargs: Additional keyword arguments passed directly to the objective_func.
                           Common examples: 'cross_criterion', 'kinship', 'kinship_penalty'.

    Returns:
        List[Tuple[str, str]]: The best mating list found by the SA algorithm.

    Raises:
        ValueError: If parameters are invalid or constraints cannot be met initially.
        TypeError: If inputs have incorrect types.
    """
    if random_seed is not None:
        np.random.seed(random_seed)
        random.seed(random_seed) # Also seed python's random for 'random.choice' etc.

    # --- Input Validation ---
    if not isinstance(selected_parents, list) or len(selected_parents) < 2:
        raise ValueError("'selected_parents' must be a list with at least 2 parents.")
    # ... (add other type/value checks for SA params) ...
    if not callable(objective_func):
        raise TypeError("'objective_func' must be a callable function.")
    if not isinstance(n_crosses, int) or n_crosses <= 0:
        raise ValueError("'n_crosses' must be a positive integer.")
    # ... (checks for temp, cooling_rate, iterations) ...

    # --- Helper: Check Constraints ---
    def check_constraints(mating_list, max_crosses_pp):
        if max_crosses_pp is None:
            return True
        counts = Counter(p for cross in mating_list for p in cross)
        return all(count <= max_crosses_pp for count in counts.values())

    # --- Generate Initial State ---
    # Start with a random valid mating list
    # Use random_mate_allocation with equal contributions for simplicity
    initial_contributions = pd.Series(1.0 / len(selected_parents), index=selected_parents)
    current_solution = random_mate_allocation(initial_contributions, n_crosses, allow_selfing)
    # Ensure initial solution respects max_crosses_per_parent if specified
    if max_crosses_per_parent is not None:
        attempts = 0
        while not check_constraints(current_solution, max_crosses_per_parent):
            current_solution = random_mate_allocation(initial_contributions, n_crosses, allow_selfing)
            attempts += 1
            if attempts > 100: # Safeguard
                raise RuntimeError("Failed to generate a valid initial solution satisfying max_crosses_per_parent.")

    # --- SA Algorithm ---
    # Pass required args + optional kwargs to the objective function
    current_objective = objective_func(
        current_solution,
        cross_criterion=cross_criterion,
        kinship=kinship,
        **obj_func_kwargs
    )
    best_solution = list(current_solution) # Make a copy
    best_objective = current_objective
    temperature = initial_temp

    print("Running Simulated Annealing...")
    for _ in trange(n_iterations):
        if temperature < 1e-6: # Avoid near-zero temperature issues
            break

        # Generate Neighbor Solution
        neighbor_solution = list(current_solution) # Copy
        valid_neighbor = False
        neighbor_attempts = 0
        while not valid_neighbor and neighbor_attempts < 50: # Try generating a valid neighbor
            neighbor_attempts += 1
            # Simple neighbor: replace one parent in one random cross
            if not neighbor_solution: continue # Should not happen if n_crosses > 0

            idx_to_change = random.randrange(len(neighbor_solution))
            cross_to_change = neighbor_solution[idx_to_change]
            parent_to_replace_idx = random.randint(0, 1) # 0 for sire, 1 for dam
            parent_to_keep = cross_to_change[1 - parent_to_replace_idx]

            # Choose a new parent different from the one being kept
            possible_new_parents = [p for p in selected_parents if p != parent_to_keep]
            if not possible_new_parents: continue # Cannot change if only one other parent exists

            new_parent = random.choice(possible_new_parents)

            # Create the new cross, ensuring order doesn't matter for checks
            new_cross = tuple(sorted((parent_to_keep, new_parent)))
            original_cross_sorted = tuple(sorted(cross_to_change))

            # Avoid replacing with the exact same cross (after sorting)
            if new_cross == original_cross_sorted: continue

            # Check selfing constraint for the new cross
            if not allow_selfing and new_cross[0] == new_cross[1]:
                continue

            # Temporarily replace the cross and check max_crosses_per_parent
            temp_solution = list(neighbor_solution)
            temp_solution[idx_to_change] = new_cross # Use the potentially modified cross
            if check_constraints(temp_solution, max_crosses_per_parent):
                neighbor_solution = temp_solution # Accept the valid neighbor
                valid_neighbor = True

        if not valid_neighbor: continue # Skip iteration if couldn't find valid neighbor

        # Evaluate Neighbor
        neighbor_objective = objective_func(
            neighbor_solution,
            cross_criterion=cross_criterion,
            kinship=kinship,
            **obj_func_kwargs
        )

        # Acceptance Criterion
        delta_objective = neighbor_objective - current_objective
        if delta_objective > 0 or random.random() < math.exp(delta_objective / temperature):
            current_solution = neighbor_solution
            current_objective = neighbor_objective

            # Update best solution found so far
            if current_objective > best_objective:
                best_solution = list(current_solution) # Copy
                best_objective = current_objective

        # Cool down
        temperature *= cooling_rate

    print(f"SA finished. Best objective found: {best_objective}")
    return best_solution


def allocate_mates_max_criterion(
    selected_parents: List[str],
    cross_criterion: pd.Series,
    n_crosses: int,
    max_crosses_per_parent: Optional[int] = None
) -> List[Tuple[str, str]]:
    """
    Allocates mating pairs to maximize a given cross criterion (e.g., MPV, UC).

    Uses a greedy approach: evaluates all possible non-selfed pairs among the
    selected parents using the provided criterion, sorts them by criterion value
    (descending), and selects the 'n_crosses' pairs with the highest values,
    subject to optional constraints on the maximum number of crosses per parent.

    Args:
        selected_parents (List[str]): A list of IDs for the parents available for mating.
        cross_criterion (pd.Series): Series containing the criterion value for potential
                                     crosses, indexed by cross name (e.g., 'P1_x_P2').
                                     Must include values for all possible pairs among
                                     selected_parents.
        n_crosses (int): The total number of crosses to generate.
        max_crosses_per_parent (Optional[int]): The maximum number of times any
                                                single parent can appear in the
                                                generated crosses. Defaults to None (no limit).

    Returns:
        List[Tuple[str, str]]: A list of generated mating pairs (parent1_id, parent2_id),
                               sorted by the criterion value (descending).

    Raises:
        TypeError: If inputs have incorrect types.
        ValueError: If n_crosses or max_crosses_per_parent are negative/invalid,
                    or if not enough valid crosses can be found under the constraints.
        KeyError: If a potential pair among selected_parents is missing from cross_criterion.
    """
    if not isinstance(selected_parents, list):
        raise TypeError("Input 'selected_parents' must be a list.")
    if not isinstance(cross_criterion, pd.Series):
        raise TypeError("Input 'cross_criterion' must be a pandas Series.")
    if not isinstance(n_crosses, int) or n_crosses < 0:
        raise ValueError("'n_crosses' must be a non-negative integer.")
    if max_crosses_per_parent is not None and (not isinstance(max_crosses_per_parent, int) or max_crosses_per_parent < 1):
         raise ValueError("'max_crosses_per_parent' must be a positive integer or None.")

    if n_crosses == 0:
        return []
    if len(selected_parents) < 2 and n_crosses > 0:
         raise ValueError("Cannot generate pairs; less than 2 parents selected.")

    possible_pairs_criteria = []
    # Generate all unique non-selfed pairs and get their criterion value
    for i in range(len(selected_parents)):
        for j in range(i + 1, len(selected_parents)):
            p1 = selected_parents[i]
            p2 = selected_parents[j]
            # Check both P1_x_P2 and P2_x_P1 in the index
            cross_name1 = f"{p1}_x_{p2}"
            cross_name2 = f"{p2}_x_{p1}"
            if cross_name1 in cross_criterion.index:
                criterion_value = cross_criterion.loc[cross_name1]
                possible_pairs_criteria.append(((p1, p2), criterion_value))
            elif cross_name2 in cross_criterion.index:
                criterion_value = cross_criterion.loc[cross_name2]
                possible_pairs_criteria.append(((p1, p2), criterion_value)) # Store consistently
            else:
                # Warning or error if a pair is missing? Error seems safer.
                raise KeyError(f"Criterion value for pair ({p1}, {p2}) not found in 'cross_criterion' Series.")

    if not possible_pairs_criteria and n_crosses > 0:
         raise ValueError("No valid pairs found in cross_criterion for the selected parents.")

    # Sort pairs by criterion value (descending)
    possible_pairs_criteria.sort(key=lambda item: item[1], reverse=True)

    # Select the top n_crosses respecting constraints
    selected_mating_list = []
    parent_usage_count = Counter()

    for pair_info in possible_pairs_criteria:
        if len(selected_mating_list) >= n_crosses:
            break # Found enough crosses

        pair, _ = pair_info
        p1, p2 = pair

        # Check max_crosses_per_parent constraint if provided
        if max_crosses_per_parent is not None:
            if parent_usage_count[p1] >= max_crosses_per_parent or \
               parent_usage_count[p2] >= max_crosses_per_parent:
                continue # Skip pair if either parent is at its limit

        # Add the pair to the list and update counts
        selected_mating_list.append(pair)
        parent_usage_count[p1] += 1
        parent_usage_count[p2] += 1

    # Check if enough crosses could be formed under the constraints
    if len(selected_mating_list) < n_crosses:
         raise ValueError(
             f"Could only generate {len(selected_mating_list)} out of {n_crosses} requested crosses "
             f"due to constraints (max_crosses_per_parent={max_crosses_per_parent})."
         )

    return selected_mating_list
