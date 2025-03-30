# src/genomic_mating/optimization/multi_objective.py
"""Functions for multi-objective optimization, like non-dominated sorting."""

import pandas as pd
import numpy as np
from typing import List, Dict, Set, Optional, Tuple, Any

# Pymoo imports
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.operators.crossover.pntx import SinglePointCrossover
from pymoo.operators.mutation.pm import PolynomialMutation
from pymoo.optimize import minimize
from pymoo.termination import get_termination

def _dominates(p_objectives: np.ndarray, q_objectives: np.ndarray) -> bool:
    """
    Checks if solution p dominates solution q.
    Assumes lower values are better for all objectives.

    Args:
        p_objectives (np.ndarray): Objective values for solution p.
        q_objectives (np.ndarray): Objective values for solution q.

    Returns:
        bool: True if p dominates q, False otherwise.
    """
    # p dominates q if p is strictly better in at least one objective
    # and no worse in all other objectives.
    p_is_better_or_equal = np.all(p_objectives <= q_objectives)
    p_is_strictly_better = np.any(p_objectives < q_objectives)
    return p_is_better_or_equal and p_is_strictly_better

def non_dominated_sort(
    objective_values: pd.DataFrame,
    maximize_objectives: Optional[List[str]] = None
) -> List[List[str]]:
    """
    Performs non-dominated sorting on a set of solutions based on their objective values.

    Assigns solutions to Pareto fronts based on dominance relationships. Assumes
    lower values are better for all objectives by default. Objectives listed in
    `maximize_objectives` will be maximized instead.

    Args:
        objective_values (pd.DataFrame): DataFrame where rows are solutions (indexed by ID)
                                         and columns are objective values.
        maximize_objectives (Optional[List[str]]): A list of column names corresponding
                                                   to objectives that should be maximized.
                                                   Defaults to None (all minimized).

    Returns:
        List[List[str]]: A list of lists, where each inner list contains the IDs
                         of solutions belonging to a Pareto front (Front 1, Front 2, ...).

    Raises:
        TypeError: If input is not a pandas DataFrame.
        ValueError: If input DataFrame is empty.
    """
    if not isinstance(objective_values, pd.DataFrame):
        raise TypeError("Input 'objective_values' must be a pandas DataFrame.")
    if objective_values.empty:
        return [] # Return empty list if no solutions

    solutions = objective_values.index.tolist()
    n_solutions = len(solutions)
    # Ensure values_matrix is float to allow in-place multiplication by -1.0
    values_matrix = objective_values.copy().astype(float).values

    # --- Transform Objectives for Maximization ---
    if maximize_objectives:
        if not isinstance(maximize_objectives, list):
            raise TypeError("'maximize_objectives' must be a list of column names.")
        for obj_name in maximize_objectives:
            if obj_name not in objective_values.columns:
                raise ValueError(f"Objective '{obj_name}' listed in 'maximize_objectives' not found in DataFrame columns.")
            # Find column index and multiply by -1
            col_idx = objective_values.columns.get_loc(obj_name)
            values_matrix[:, col_idx] *= -1.0

    # --- Algorithm Initialization ---
    # domination_counts[i]: number of solutions that dominate solution i
    domination_counts: Dict[str, int] = {sol_id: 0 for sol_id in solutions}
    # dominated_solutions[i]: set of solutions dominated by solution i
    dominated_solutions: Dict[str, Set[str]] = {sol_id: set() for sol_id in solutions}
    # fronts[k]: list of solutions in front k
    fronts: List[List[str]] = [[]] # Initialize the first front (F_1)

    # --- Calculate Domination Counts and Sets ---
    for i in range(n_solutions):
        p_id = solutions[i]
        p_vals = values_matrix[i, :]
        for j in range(n_solutions):
            if i == j:
                continue
            q_id = solutions[j]
            q_vals = values_matrix[j, :]

            if _dominates(p_vals, q_vals):
                # p dominates q
                dominated_solutions[p_id].add(q_id)
            elif _dominates(q_vals, p_vals):
                # q dominates p
                domination_counts[p_id] += 1

        # If p is not dominated by any other solution, add it to the first front
        if domination_counts[p_id] == 0:
            fronts[0].append(p_id)

    # --- Build Subsequent Fronts ---
    k = 0 # Front counter (starts at 0 for F_1)
    while fronts[k]: # While the current front is not empty
        next_front: List[str] = []
        for p_id in fronts[k]:
            for q_id in dominated_solutions[p_id]:
                domination_counts[q_id] -= 1
                if domination_counts[q_id] == 0:
                    # q belongs to the next front
                    next_front.append(q_id)
        k += 1
        if next_front:
            fronts.append(next_front)
        else:
            break # No more fronts

    return fronts


# --- Pymoo Implementation for Multi-Objective Mating ---

class MatingProblem(Problem):
    """
    Pymoo Problem definition for multi-objective mate selection.

    Optimizes for maximizing genetic gain and minimizing coancestry.
    Decision variables represent pairs of parent indices.
    """
    def __init__(self,
                 n_candidates: int,
                 n_matings: int,
                 ebvs: np.ndarray,
                 grm: pd.DataFrame,
                 maximize_gain: bool = True,
                 minimize_coancestry: bool = True):
        """
        Initializes the MatingProblem.

        Args:
            n_candidates (int): Number of potential parents.
            n_matings (int): Number of matings to select.
            ebvs (np.ndarray): Array of estimated breeding values for candidates.
            grm (pd.DataFrame): Genomic relationship matrix (candidates x candidates).
            maximize_gain (bool): If True, genetic gain is maximized (objective value negated).
                                  Defaults to True.
            minimize_coancestry (bool): If True, coancestry is minimized.
                                        Defaults to True.
        """
        if not isinstance(grm, pd.DataFrame):
             raise TypeError("GRM must be a pandas DataFrame.")
        if grm.shape[0] != n_candidates or grm.shape[1] != n_candidates:
            raise ValueError("GRM dimensions must match n_candidates.")
        if len(ebvs) != n_candidates:
            raise ValueError("Length of EBVs must match n_candidates.")

        self.n_candidates = n_candidates
        self.n_matings = n_matings
        self.ebvs = ebvs
        # Ensure GRM values are accessible by integer index
        self.grm_values = grm.values
        self.maximize_gain = maximize_gain
        self.minimize_coancestry = minimize_coancestry

        # Define the problem for pymoo
        # Each variable represents a parent index (2 parents per mating)
        # xl=0, xu=n_candidates-1 ensures indices are valid
        super().__init__(n_var=n_matings * 2, # 2 parents per mating
                         n_obj=2,             # Gain and Coancestry
                         n_constr=0,          # No constraints implemented here yet
                         xl=0,
                         xu=n_candidates - 1,
                         elementwise_evaluation=False, # Evaluate population at once
                         vtype=int)           # Variables are integer indices

    def _evaluate(self, X: np.ndarray, out: Dict[str, Any], *args, **kwargs):
        """
        Evaluates a population of solutions (sets of matings).

        Args:
            X (np.ndarray): A 2D array where each row is a solution's parent indices
                            [ [p1_m1_s1, p2_m1_s1, ...], [p1_m1_s2, p2_m1_s2, ...], ... ].
            out (Dict[str, Any]): Dictionary to store the output objective values ('F').
        """
        # X is now a 2D array (n_solutions, n_var)
        n_solutions = X.shape[0]
        objectives = np.full((n_solutions, self.n_obj), np.inf) # Initialize with penalty

        for i in range(n_solutions):
            x_sol = X[i, :] # Get the i-th solution
            mating_indices = x_sol.reshape((self.n_matings, 2))

            total_gain_sol = 0.0
            total_coancestry_sol = 0.0
            valid_solution = True

            for p1_idx, p2_idx in mating_indices:
                # Ensure indices are integers for numpy array access
                p1_idx_int = int(p1_idx)
                p2_idx_int = int(p2_idx)

                # Check bounds rigorously using integer indices
                if not (0 <= p1_idx_int < self.n_candidates and 0 <= p2_idx_int < self.n_candidates):
                    valid_solution = False
                    # print(f"Warning: Invalid indices in solution {i}: {p1_idx_int}, {p2_idx_int}") # Debugging
                    break # Stop evaluating this invalid solution

                # Calculate gain for the cross (average of parent EBVs) using integer indices
                gain = 0.5 * (self.ebvs[p1_idx_int] + self.ebvs[p2_idx_int])
                total_gain_sol += gain

                # Calculate coancestry for the cross (GRM value between parents) using integer indices
                coancestry = self.grm_values[p1_idx_int, p2_idx_int]
                total_coancestry_sol += coancestry

            if not valid_solution:
                # Penalty already set by initialization with np.inf
                continue

            avg_gain = total_gain_sol / self.n_matings if self.n_matings > 0 else 0.0
            avg_coancestry = total_coancestry_sol / self.n_matings if self.n_matings > 0 else 0.0

            # Apply directionality (pymoo minimizes by default)
            obj1 = -avg_gain if self.maximize_gain else avg_gain
            obj2 = avg_coancestry if self.minimize_coancestry else -avg_coancestry
            objectives[i, :] = [obj1, obj2]

        out["F"] = objectives # Return the 2D array of objectives


def solve_multi_objective_mating(
    candidates: List[str],
    ebvs: pd.Series,
    grm: pd.DataFrame,
    num_matings: int,
    population_size: int = 100,
    num_generations: int = 100,
    seed: Optional[int] = None,
    verbose: bool = False
) -> Dict[str, Any]:
    """
    Solves the multi-objective mate selection problem using NSGA-II.

    Args:
        candidates (List[str]): List of candidate IDs.
        ebvs (pd.Series): Estimated breeding values indexed by candidate ID.
        grm (pd.DataFrame): Genomic relationship matrix indexed/columned by candidate ID.
        num_matings (int): The number of matings to determine.
        population_size (int): Population size for the genetic algorithm.
        num_generations (int): Number of generations for the genetic algorithm.
        seed (Optional[int]): Random seed for reproducibility.
        verbose (bool): If True, print progress information from the solver.

    Returns:
        Dict[str, Any]: A dictionary containing:
            - 'pareto_front_solutions': List of dictionaries, each representing a solution
              on the Pareto front. Each dictionary contains:
                - 'mating_plan': List of tuples [(parent1_id, parent2_id), ...].
                - 'objectives': Tuple (average_gain, average_coancestry).
            - 'history': The optimization history object from pymoo (can be large).
            - 'algorithm_details': Dictionary with algorithm parameters used.

    Raises:
        ValueError: If inputs are inconsistent.
        TypeError: If input types are incorrect.
    """
    if not isinstance(candidates, list):
        raise TypeError("Candidates must be a list of IDs.")
    if not isinstance(ebvs, pd.Series):
        raise TypeError("EBVs must be a pandas Series.")
    if not isinstance(grm, pd.DataFrame):
        raise TypeError("GRM must be a pandas DataFrame.")
    if not set(candidates).issubset(set(ebvs.index)):
        raise ValueError("All candidates must be present in EBV index.")
    if not set(candidates).issubset(set(grm.index)) or not set(candidates).issubset(set(grm.columns)):
        raise ValueError("All candidates must be present in GRM index and columns.")

    n_candidates = len(candidates)
    if n_candidates == 0:
        raise ValueError("Candidate list cannot be empty.")
    if num_matings <= 0:
        raise ValueError("Number of matings must be positive.")

    # Align EBVs and GRM to the candidate list order
    ebvs_aligned = ebvs.loc[candidates].values
    grm_aligned = grm.loc[candidates, candidates] # Keep as DataFrame for MatingProblem init

    # --- Setup Pymoo Problem and Algorithm ---
    problem = MatingProblem(
        n_candidates=n_candidates,
        n_matings=num_matings,
        ebvs=ebvs_aligned,
        grm=grm_aligned, # Pass the aligned DataFrame
        maximize_gain=True,
        minimize_coancestry=True
    )

    algorithm = NSGA2(
        pop_size=population_size,
        sampling=IntegerRandomSampling(),
        crossover=SinglePointCrossover(prob=0.9),
        mutation=PolynomialMutation(prob=1.0 / problem.n_var, eta=20), # Standard mutation prob
        eliminate_duplicates=True
    )

    termination = get_termination("n_gen", num_generations)

    # --- Run Optimization ---
    print(f"Starting NSGA-II optimization for {num_generations} generations with pop size {population_size}...")
    result = minimize(problem,
                      algorithm,
                      termination,
                      seed=seed,
                      save_history=True,
                      verbose=verbose)
    print("Optimization finished.")

    # --- Process Results ---
    pareto_solutions = []
    if result.X is not None and result.F is not None:
        # result.X contains the decision variables (parent indices) for non-dominated solutions
        # result.F contains the objective values for non-dominated solutions
        for i in range(len(result.X)):
            solution_indices = result.X[i].reshape((num_matings, 2))
            mating_plan_ids = []
            for p1_idx, p2_idx in solution_indices:
                # Map indices back to original candidate IDs, ensuring they are integers
                p1_id = candidates[int(p1_idx)]
                p2_id = candidates[int(p2_idx)]
                mating_plan_ids.append(tuple(sorted((p1_id, p2_id)))) # Store sorted tuple

            # Objectives: result.F[i] contains [-avg_gain, avg_coancestry]
            # Convert back to original scale: [avg_gain, avg_coancestry]
            objectives_original_scale = (-result.F[i][0], result.F[i][1])

            pareto_solutions.append({
                'mating_plan': mating_plan_ids,
                'objectives': objectives_original_scale # (avg_gain, avg_coancestry)
            })
    else:
        print("Warning: Optimization did not yield any results (result.X or result.F is None).")


    return {
        'pareto_front_solutions': pareto_solutions,
        'history': result.history,
        'algorithm_details': {
            'name': 'NSGA-II',
            'population_size': population_size,
            'num_generations': num_generations,
            'seed': seed
        }
    }
