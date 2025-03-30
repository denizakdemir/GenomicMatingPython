# src/genomic_mating/prediction/bayesian_ridge.py
"""Bayesian Ridge Regression for genomic prediction."""

import numpy as np
import pandas as pd
from typing import Tuple

# Import sklearn conditionally
try:
    from sklearn.linear_model import BayesianRidge
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

def calculate_bayesian_ridge(y: pd.Series, M: pd.DataFrame, **kwargs) -> Tuple[float, pd.Series, pd.Series]:
    """
    Calculates intercept, marker effects, and GEBVs using Bayesian Ridge Regression.

    Uses scikit-learn's BayesianRidge implementation. Assumes the model
    y = intercept + M*a + e.

    Args:
        y (pd.Series): Series of phenotypes, indexed by individual IDs.
        M (pd.DataFrame): Marker genotype matrix (individuals x markers), indexed by
                          individual IDs. Standardization is recommended beforehand.
        **kwargs: Additional keyword arguments to pass to the
                  sklearn.linear_model.BayesianRidge constructor (e.g., n_iter, tol,
                  alpha_1, alpha_2, lambda_1, lambda_2).

    Returns:
        Tuple[float, pd.Series, pd.Series]: A tuple containing:
            - intercept (float): Estimated intercept term.
            - marker_effects (pd.Series): Estimated marker effects, indexed by marker ID.
            - gebvs (pd.Series): Calculated GEBVs (u = Ma), indexed by individual ID.

    Raises:
        ImportError: If scikit-learn is not installed.
        ValueError: If dimensions mismatch after alignment or input is empty.
        TypeError: If inputs are not pandas Series/DataFrame where expected.
    """
    if not SKLEARN_AVAILABLE:
        raise ImportError("scikit-learn is required for Bayesian Ridge Regression. Please install it.")

    # --- Input Validation ---
    if not isinstance(y, pd.Series):
        raise TypeError("Input 'y' must be a pandas Series.")
    if not isinstance(M, pd.DataFrame):
        raise TypeError("Input 'M' must be a pandas DataFrame.")

    # --- Data Alignment ---
    common_ids = y.index.intersection(M.index)
    if len(common_ids) == 0:
        raise ValueError("No common individuals found between phenotypes and marker matrix.")

    y_aligned = y.loc[common_ids]
    M_aligned = M.loc[common_ids]

    if y_aligned.empty or M_aligned.empty:
        raise ValueError("Aligned phenotype or marker data is empty.")

    # Convert to numpy arrays
    y_np = y_aligned.values
    M_np = M_aligned.values

    # --- Bayesian Ridge Regression ---
    # Initialize and fit the model
    # Pass any extra kwargs to the model constructor
    model = BayesianRidge(fit_intercept=True, compute_score=False, **kwargs)
    try:
        model.fit(M_np, y_np)
    except Exception as e:
        raise RuntimeError(f"BayesianRidge model fitting failed: {e}")

    # Extract results
    intercept = model.intercept_
    marker_effects_np = model.coef_

    # Calculate GEBVs: u = M * a (using the same M matrix the effects were estimated on)
    gebvs_np = M_np @ marker_effects_np

    # --- Format Output ---
    marker_ids = M_aligned.columns
    marker_effects = pd.Series(marker_effects_np, index=marker_ids, name='MarkerEffects_BR')
    gebvs = pd.Series(gebvs_np, index=common_ids, name='GEBV_BR')

    return intercept, marker_effects, gebvs
