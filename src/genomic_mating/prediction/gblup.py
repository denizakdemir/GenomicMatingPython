# src/genomic_mating/prediction/gblup.py
"""Genomic Best Linear Unbiased Prediction (GBLUP)."""

import warnings
import numpy as np
import pandas as pd
from numpy.linalg import inv, solve, eigvalsh

def calculate_gblup(y: pd.Series, G: pd.DataFrame, var_g: float, var_e: float, X: pd.DataFrame = None) -> pd.Series:
    """
    Calculates Genomic Estimated Breeding Values (GEBVs) using GBLUP.

    Assumes the model y = Xb + u + e, where u ~ N(0, G*var_g) and e ~ N(0, I*var_e).
    Uses the direct inversion method based on Henderson's mixed model equations.

    Args:
        y (pd.Series): Series of phenotypes, indexed by individual IDs.
        G (pd.DataFrame): Genomic Relationship Matrix (GRM), indexed by individual IDs.
        var_g (float): Genetic variance component.
        var_e (float): Residual variance component.
        X (pd.DataFrame, optional): Incidence matrix for fixed effects, indexed by
            individual IDs. If None, assumes a model with only an intercept.
            Defaults to None.

    Returns:
        pd.Series: Calculated GEBVs, indexed by individual IDs.

    Raises:
        ValueError: If variance components are non-positive, or if dimensions mismatch
                    after alignment.
        TypeError: If inputs are not pandas Series/DataFrame where expected.
        np.linalg.LinAlgError: If matrix inversion fails (e.g., singular matrix).
    """
    # --- Input Validation ---
    if not isinstance(y, pd.Series):
        raise TypeError("Input 'y' must be a pandas Series.")
    if not isinstance(G, pd.DataFrame):
        raise TypeError("Input 'G' must be a pandas DataFrame.")
    if X is not None and not isinstance(X, pd.DataFrame):
        raise TypeError("Input 'X' must be a pandas DataFrame or None.")
    if var_g <= 0 or var_e <= 0:
        raise ValueError("Variance components (var_g, var_e) must be positive.")

    # --- Data Alignment ---
    common_ids = y.index.intersection(G.index)
    if X is not None:
        common_ids = common_ids.intersection(X.index)

    if len(common_ids) == 0:
        raise ValueError("No common individuals found between phenotypes, GRM, and fixed effects.")

    y_aligned = y.loc[common_ids]
    G_aligned = G.loc[common_ids, common_ids]

    if X is None:
        # Default to intercept-only model if X is not provided
        X_aligned = pd.DataFrame(np.ones((len(common_ids), 1)), index=common_ids, columns=['Intercept'])
    else:
        X_aligned = X.loc[common_ids]

    n = len(common_ids) # Number of individuals

    # Convert to numpy arrays for calculations
    y_np = y_aligned.values
    G_np = G_aligned.values
    X_np = X_aligned.values

    # --- Check GRM Positive Semi-Definiteness and Bend if Necessary ---
    min_eigenvalue = np.min(eigvalsh(G_np))
    epsilon = 1e-6
    if min_eigenvalue < -epsilon: # Allow for small numerical noise around zero
        warnings.warn(
            f"GRM is not positive semi-definite (min eigenvalue: {min_eigenvalue:.4g}). "
            f"Adding epsilon={epsilon} to the diagonal for numerical stability.",
            UserWarning
        )
        G_np += np.identity(n) * epsilon
        # Re-check after bending (optional, for debugging)
        # min_eigenvalue_bent = np.min(eigvalsh(G_np))
        # print(f"Min eigenvalue after bending: {min_eigenvalue_bent:.4g}")


    # --- GBLUP Calculation (using Henderson's equations derived form) ---
    alpha = var_g / var_e
    I = np.identity(n)

    # Calculate M = alpha*G + I
    M = alpha * G_np + I

    # Calculate M inverse (V inverse scaled by var_e)
    try:
        M_inv = inv(M) # V_inv_scaled = (alpha*G + I)^-1
    except np.linalg.LinAlgError as e:
        raise np.linalg.LinAlgError(f"Matrix inversion of (alpha*G + I) failed. Check GRM properties. Original error: {e}")

    # Calculate b_hat = (X' M_inv X)^-1 * X' M_inv y
    X_M_inv = X_np.T @ M_inv
    X_M_inv_X = X_M_inv @ X_np
    X_M_inv_y = X_M_inv @ y_np

    try:
        # Solve (X' M_inv X) * b_hat = (X' M_inv y) for b_hat
        b_hat = solve(X_M_inv_X, X_M_inv_y)
    except np.linalg.LinAlgError as e:
        raise np.linalg.LinAlgError(f"Solving for fixed effects (b_hat) failed. Check design matrix X. Original error: {e}")

    # Calculate residuals = y - X*b_hat
    residuals = y_np - X_np @ b_hat

    # Calculate u_hat = alpha * G * M_inv * residuals
    # u_hat = var_g * G * V_inv * residuals
    u_hat_np = alpha * G_np @ M_inv @ residuals

    # --- Format Output ---
    gebvs = pd.Series(u_hat_np, index=common_ids, name='GEBV')

    return gebvs
