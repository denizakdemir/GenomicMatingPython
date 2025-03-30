# src/genomic_mating/selection/ocs.py
"""Functions for Optimal Contribution Selection (OCS)."""

import pandas as pd
import numpy as np
from typing import Optional
from scipy.optimize import minimize, Bounds, LinearConstraint, NonlinearConstraint
from typing import Union # Import Union

def optimal_contribution_selection_qp(
    gebvs_or_index_values: Union[pd.Series, pd.DataFrame],
    kinship: pd.DataFrame,
    max_avg_kinship: float,
    weights: Optional[pd.Series] = None, # Add weights parameter
    max_c: Optional[float] = None
) -> pd.Series:
    """
    Calculates optimal parental contributions using Quadratic Programming (QP).

    Maximizes genetic gain (c'g) or a weighted index (c'(Wg)) subject to
    constraints on average kinship (0.5 * c'Ac <= max_avg_kinship, where A=2*kinship),
    sum of contributions (sum(c)=1), and optionally individual contributions
    (0 <= c_i <= max_c).

    Uses scipy.optimize.minimize with the SLSQP method.

    Args:
        gebvs_or_index_values (Union[pd.Series, pd.DataFrame]): Series containing GEBVs
            or pre-calculated index values, indexed by individual ID. OR DataFrame
            containing GEBVs for multiple traits (columns) indexed by individual ID.
            If DataFrame, 'weights' must also be provided.
        kinship (pd.DataFrame): DataFrame containing the kinship matrix, indexed
                                by individual ID.
        max_avg_kinship (float): The maximum allowable average kinship (coancestry)
                                 in the next generation.
        weights (Optional[pd.Series]): Series containing the economic weight for each trait,
                                       indexed by trait name. Required if gebvs_or_index_values
                                       is a DataFrame. Defaults to None.
        max_c (Optional[float]): The maximum allowable contribution for any single
                                 individual. If None, no upper bound is set besides 1.
                                 Defaults to None.

    Returns:
        pd.Series: Optimal contributions for each individual, indexed by ID.
                   Returns NaNs if optimization fails.

    Raises:
        TypeError: If inputs have incorrect types.
        ValueError: If max_avg_kinship is invalid, weights are missing/invalid,
                    or data alignment fails.
        ImportError: If scipy is not installed.
    """
    if not isinstance(gebvs_or_index_values, (pd.Series, pd.DataFrame)):
        raise TypeError("Input 'gebvs_or_index_values' must be a pandas Series or DataFrame.")
    if isinstance(gebvs_or_index_values, pd.DataFrame) and weights is None:
        raise ValueError("Weights must be provided if GEBVs are given as a DataFrame.")
    if weights is not None and not isinstance(weights, pd.Series):
        raise TypeError("Input 'weights' must be a pandas Series or None.")
    if not isinstance(kinship, pd.DataFrame):
        raise TypeError("Input 'kinship' must be a pandas DataFrame.")
    if not isinstance(max_avg_kinship, (int, float)) or max_avg_kinship < 0:
        raise ValueError("'max_avg_kinship' must be a non-negative number.")
    if max_c is not None and (not isinstance(max_c, (int, float)) or not (0 < max_c <= 1)):
        raise ValueError("'max_c' must be a number between 0 and 1.")

    # --- Determine the objective vector 'g' ---
    if isinstance(gebvs_or_index_values, pd.Series):
        g_values = gebvs_or_index_values
    else: # It's a DataFrame, calculate index
        gebv_df = gebvs_or_index_values
        # Align traits between GEBVs and weights
        common_traits = gebv_df.columns.intersection(weights.index)
        if len(common_traits) == 0:
            raise ValueError("No common traits found between GEBV columns and weights index.")
        if len(common_traits) != len(weights):
            print(f"Warning: Not all weights used. Using weights for traits: {', '.join(common_traits)}")
        if len(common_traits) != len(gebv_df.columns):
             print(f"Warning: Not all GEBV traits have weights. Using GEBVs for traits: {', '.join(common_traits)}")

        gebv_aligned_df = gebv_df[common_traits]
        weights_aligned = weights.loc[common_traits]
        g_values = gebv_aligned_df.dot(weights_aligned)
        g_values.name = "IndexValue"

    # --- Align g_values and kinship ---
    common_ids = g_values.index.intersection(kinship.index)
    if len(common_ids) == 0:
        raise ValueError("No common individuals found between objective values and kinship matrix.")
    if len(common_ids) != len(g_values) or len(common_ids) != len(kinship):
         print("Warning: Not all individuals in objective values or kinship matrix were aligned.") # Use warnings module later

    g_aligned = g_values.loc[common_ids]
    kinship_aligned = kinship.loc[common_ids, common_ids]

    n = len(common_ids)
    g = g_aligned.values
    K = kinship_aligned.values
    A = 2 * K # Additive relationship matrix A = 2 * Kinship

    # --- Define QP Problem for scipy.optimize.minimize ---
    # Objective function: Maximize c'g -> Minimize -c'g
    def objective(c):
        return -c @ g

    # Constraints
    constraints = []

    # 1. Sum of contributions = 1 (LinearConstraint)
    # lb <= A @ x <= ub -> Here: 1 <= sum(c) <= 1
    constraints.append(LinearConstraint(np.ones(n), lb=1.0, ub=1.0))

    # 2. Average kinship <= max_avg_kinship (NonlinearConstraint)
    # lb <= fun(x) <= ub -> Here: 0 <= 0.5 * c'Ac <= max_avg_kinship
    # Note: scipy expects the function to return the constrained value (0.5 * c'Ac)
    def avg_kinship_constraint(c):
        return 0.5 * c @ A @ c
    constraints.append(NonlinearConstraint(avg_kinship_constraint, lb=0.0, ub=max_avg_kinship))

    # Bounds for individual contributions (c_i)
    lower_bound = 0.0
    upper_bound = max_c if max_c is not None else 1.0
    bounds = Bounds(lb=lower_bound, ub=upper_bound)

    # Initial guess (equal contribution)
    c_init = np.ones(n) / n

    # --- Solve the QP Problem ---
    result = minimize(
        objective,
        c_init,
        method='SLSQP', # Sequential Least Squares Quadratic Programming
        bounds=bounds,
        constraints=constraints,
        options={'ftol': 1e-9, 'disp': False} # Adjust tolerance, disable verbose output
    )

    # --- Process Results ---
    if not result.success:
        # Optimization failed, raise an error
        raise RuntimeError(f"OCS optimization failed. Solver status: {result.status}, Message: {result.message}")
    
    # Optimization succeeded, process results
    # Clean up small negative values due to solver tolerance
    optimal_c = np.maximum(result.x, 0)
    
    # Check if sum is close to 1 before normalizing
    sum_c = optimal_c.sum()
    if not np.isclose(sum_c, 1.0):
         warnings.warn(f"OCS contributions sum ({sum_c:.6f}) is not close to 1. Renormalizing.", UserWarning)
         if sum_c > 1e-9: # Avoid division by zero if sum is effectively zero
             optimal_c /= sum_c
         else:
             # If the sum is zero (or very close), indicates no valid solution found
             # perhaps due to constraints. Return NaNs or raise? Raise for clarity.
             raise ValueError("OCS optimization resulted in zero total contribution. Check constraints and inputs.")

    contributions = pd.Series(optimal_c, index=common_ids, name='OptimalContributions')
    
    # Final check for NaNs after processing (shouldn't happen if solver succeeded and sum>0)
    if contributions.isnull().any():
        warnings.warn("NaN values detected in final OCS contributions after processing.", UserWarning)
        # Optionally raise error here too, or let the calling code handle NaNs
        # raise ValueError("NaN values encountered in final OCS contributions.")

    return contributions
