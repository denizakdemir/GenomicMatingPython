# src/genomic_mating/prediction/rrblup.py
"""Ridge Regression Best Linear Unbiased Prediction (RR-BLUP)."""

import numpy as np
import pandas as pd
from numpy.linalg import solve, lstsq # Import lstsq
from typing import Tuple, Optional
import warnings # Import warnings
import traceback # Import traceback for detailed error printing

def calculate_rrblup(
    y: pd.Series,
    M: pd.DataFrame,
    lambda_val: float,
    X: Optional[pd.DataFrame] = None,
    standardize_markers: bool = True
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Calculates marker effects, fixed effects, and GEBVs using RR-BLUP.
    (Includes extra debugging prints)
    """
    print("[calculate_rrblup] Starting function...")
    try:
        # --- Input Validation ---
        if not isinstance(y, pd.Series): raise TypeError("Input 'y' must be a pandas Series.")
        if not isinstance(M, pd.DataFrame): raise TypeError("Input 'M' must be a pandas DataFrame.")
        if X is not None and not isinstance(X, pd.DataFrame): raise TypeError("Input 'X' must be a pandas DataFrame or None.")
        if not isinstance(lambda_val, (int, float)) or lambda_val <= 0: raise ValueError("Input 'lambda_val' must be a positive number.")
        print("[calculate_rrblup] Input validation passed.")

        # --- Data Alignment ---
        print("[calculate_rrblup] Aligning data...")
        common_ids = y.index.intersection(M.index)
        if X is not None: common_ids = common_ids.intersection(X.index)
        if len(common_ids) == 0: raise ValueError("No common individuals found.")

        y_aligned = y.loc[common_ids]
        M_aligned = M.loc[common_ids]
        if X is None: X_aligned = pd.DataFrame(np.ones((len(common_ids), 1)), index=common_ids, columns=['Intercept'])
        else: X_aligned = X.loc[common_ids]

        n_individuals, n_markers = M_aligned.shape
        n_fixed_effects = X_aligned.shape[1]
        print(f"[calculate_rrblup] Aligned data: {n_individuals} ind, {n_markers} markers, {n_fixed_effects} fixed effects.")

        # Convert to numpy arrays
        print("[calculate_rrblup] Converting to numpy arrays...")
        y_np = y_aligned.values
        M_np = M_aligned.values
        X_np = X_aligned.values
        print("[calculate_rrblup] Conversion done.")

        # --- Marker Standardization (Optional) ---
        if standardize_markers:
            print("[calculate_rrblup] Standardizing markers...")
            M_mean = np.mean(M_np, axis=0)
            M_std = np.std(M_np, axis=0)
            M_std[M_std == 0] = 1.0
            M_std_np = (M_np - M_mean) / M_std
            print("[calculate_rrblup] Standardization done.")
        else:
            M_std_np = M_np
            print("[calculate_rrblup] Standardization skipped.")

        # --- RR-BLUP MME Calculation ---
        print("[calculate_rrblup] Assembling MME components...")
        XtX = X_np.T @ X_np
        XtM_std = X_np.T @ M_std_np
        MtX_std = M_std_np.T @ X_np
        MtM_std = M_std_np.T @ M_std_np
        lambda_I = np.identity(n_markers) * lambda_val
        print("[calculate_rrblup] MME components calculated.")

        print("[calculate_rrblup] Assembling LHS matrix...")
        LHS_top = np.hstack((XtX, XtM_std))
        LHS_bottom = np.hstack((MtX_std, MtM_std + lambda_I))
        LHS = np.vstack((LHS_top, LHS_bottom))
        print(f"[calculate_rrblup] LHS shape: {LHS.shape}, LHS is finite: {np.all(np.isfinite(LHS))}")

        print("[calculate_rrblup] Assembling RHS vector...")
        Xty = X_np.T @ y_np
        Mty_std = M_std_np.T @ y_np
        RHS = np.concatenate((Xty, Mty_std))
        print(f"[calculate_rrblup] RHS shape: {RHS.shape}, RHS is finite: {np.all(np.isfinite(RHS))}")

        print("[calculate_rrblup] Solving MME using lstsq...")
        solution, residuals, rank, s = lstsq(LHS, RHS, rcond=None)
        print(f"[calculate_rrblup] lstsq completed. Rank: {rank}, LHS shape: {LHS.shape}")
        if rank < LHS.shape[1]:
             warnings.warn(f"RR-BLUP MME matrix rank deficient (rank {rank} < {LHS.shape[1]}).", UserWarning)

        print("[calculate_rrblup] Extracting solutions...")
        fixed_effects_np = solution[:n_fixed_effects]
        marker_effects_np = solution[n_fixed_effects:]

        # Check for NaN/Inf in raw solutions
        if not np.all(np.isfinite(fixed_effects_np)):
            print(f"[calculate_rrblup] ERROR: Non-finite values in fixed_effects_np: {fixed_effects_np}")
            raise ValueError("Non-finite values encountered in fixed effects solution.")
        if not np.all(np.isfinite(marker_effects_np)):
            print(f"[calculate_rrblup] ERROR: Non-finite values in marker_effects_np: {marker_effects_np[:10]}...")
            raise ValueError("Non-finite values encountered in marker effects solution.")
        print("[calculate_rrblup] Solutions are finite.")

        print("[calculate_rrblup] Calculating GEBVs...")
        gebvs_np = M_std_np @ marker_effects_np
        if not np.all(np.isfinite(gebvs_np)):
             print(f"[calculate_rrblup] WARNING: Non-finite values encountered in GEBVs: {gebvs_np[:10]}...")
             # Don't raise error, but allow NaN propagation

        # --- Format Output ---
        print("[calculate_rrblup] Formatting output...")
        fixed_effect_names = X_aligned.columns
        marker_ids = M_aligned.columns
        fixed_effects = pd.Series(fixed_effects_np, index=fixed_effect_names, name='FixedEffects')
        marker_effects = pd.Series(marker_effects_np, index=marker_ids, name='MarkerEffects')
        gebvs = pd.Series(gebvs_np, index=common_ids, name='GEBV_RR')
        print("[calculate_rrblup] Finished successfully.")

        return fixed_effects, marker_effects, gebvs

    except Exception as e:
        print(f"[calculate_rrblup] EXCEPTION occurred: {e}")
        traceback.print_exc() # Print full traceback
        # Re-raise the exception so nbconvert knows it failed
        raise e
