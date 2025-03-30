# src/genomic_mating/prediction/bayesa.py
"""Bayesian Regression A (BayesA) for genomic prediction."""

import numpy as np
import pandas as pd
from typing import Tuple, Optional
from tqdm.auto import trange # Progress bar

def calculate_bayesa(
    y: pd.Series,
    M: pd.DataFrame,
    n_iter: int = 1500,
    burn_in: int = 500,
    var_e_prior_scale: float = 0.1,
    var_e_prior_df: float = 3.0,
    var_a_prior_scale: float = 0.1, # Prior scale for individual marker variances
    var_a_prior_df: float = 3.0,    # Prior df for individual marker variances
    random_seed: Optional[int] = None
) -> Tuple[float, pd.Series, pd.Series]:
    """
    Calculates intercept, marker effects, and GEBVs using BayesA Regression.

    Uses a Gibbs sampler. Assumes the model y = intercept + sum(M_j*a_j) + e,
    where each marker effect a_j ~ N(0, var_aj) and var_aj is drawn from a
    scaled inverse chi-squared distribution.

    Args:
        y (pd.Series): Series of phenotypes, indexed by individual IDs.
        M (pd.DataFrame): Marker genotype matrix (individuals x markers), indexed by
                          individual IDs. Markers should ideally be centered.
        n_iter (int): Total number of MCMC iterations.
        burn_in (int): Number of initial iterations to discard (burn-in).
        var_e_prior_scale (float): Scale parameter for the scaled inverse chi-squared prior of var_e.
        var_e_prior_df (float): Degrees of freedom for the scaled inverse chi-squared prior of var_e.
        var_a_prior_scale (float): Scale parameter for the scaled inverse chi-squared prior of marker variances (var_aj).
        var_a_prior_df (float): Degrees of freedom for the scaled inverse chi-squared prior of marker variances (var_aj).
        random_seed (Optional[int]): Seed for the random number generator for reproducibility.

    Returns:
        Tuple[float, pd.Series, pd.Series]: A tuple containing:
            - intercept (float): Posterior mean of the intercept term.
            - marker_effects (pd.Series): Posterior mean of marker effects, indexed by marker ID.
            - gebvs (pd.Series): Calculated GEBVs (u = Ma), indexed by individual ID.

    Raises:
        TypeError: If inputs have incorrect types.
        ValueError: If dimensions mismatch or parameters are invalid.
    """
    if random_seed is not None:
        np.random.seed(random_seed)

    # --- Input Validation ---
    if not isinstance(y, pd.Series):
        raise TypeError("Input 'y' must be a pandas Series.")
    if not isinstance(M, pd.DataFrame):
        raise TypeError("Input 'M' must be a pandas DataFrame.")
    if n_iter <= 0 or burn_in < 0 or burn_in >= n_iter:
        raise ValueError("Invalid MCMC parameters (n_iter, burn_in).")
    # Add checks for prior parameters if needed

    # --- Data Alignment & Preparation ---
    common_ids = y.index.intersection(M.index)
    if len(common_ids) == 0:
        raise ValueError("No common individuals found between phenotypes and marker matrix.")

    y_aligned = y.loc[common_ids]
    M_aligned = M.loc[common_ids]

    n_samples = len(y_aligned)
    n_markers = M_aligned.shape[1]

    # Center y and M
    y_mean = y_aligned.mean()
    y_centered = y_aligned.values - y_mean
    M_mean = M_aligned.mean(axis=0)
    M_centered = M_aligned.values - M_mean.values

    # --- Initialization ---
    intercept = y_mean
    marker_effects = np.zeros(n_markers)
    var_e = np.var(y_centered) * 0.5
    # Initialize individual marker variances
    var_aj = np.full(n_markers, np.var(y_centered) * 0.5 / n_markers)

    # Storage for posterior samples
    n_store = n_iter - burn_in
    intercept_samples = np.zeros(n_store)
    marker_effects_samples = np.zeros((n_store, n_markers))
    var_e_samples = np.zeros(n_store)
    var_aj_samples = np.zeros((n_store, n_markers)) # Store individual variances

    # --- Gibbs Sampler ---
    print("Running BayesA Gibbs Sampler...")
    for i in trange(n_iter):
        # Calculate current residuals
        current_gebv = M_centered @ marker_effects
        residuals = y_centered - current_gebv

        # 1. Sample var_e (Residual Variance)
        scale_e = (np.sum(residuals**2) + var_e_prior_scale * var_e_prior_df)
        df_e = n_samples + var_e_prior_df
        var_e = scale_e / np.random.chisquare(df_e)

        # 2. Sample individual marker variances (var_aj)
        scale_aj = (marker_effects**2 + var_a_prior_scale * var_a_prior_df)
        df_aj = 1 + var_a_prior_df # df for each marker variance
        var_aj = scale_aj / np.random.chisquare(df_aj, size=n_markers)
        # Prevent division by zero later if variance is extremely small
        var_aj[var_aj < 1e-10] = 1e-10

        # 3. Sample Marker Effects (a_j)
        for j in range(n_markers):
            # Remove effect of marker j from residuals
            residual_j = residuals + M_centered[:, j] * marker_effects[j]
            M_j = M_centered[:, j]
            MjtMj = np.dot(M_j, M_j)

            # Calculate posterior mean and variance for a_j
            rhs_j = np.dot(M_j, residual_j)
            lhs_j = MjtMj + var_e / var_aj[j] # Use specific variance var_aj[j]
            mean_aj = rhs_j / lhs_j
            var_post_aj = var_e / lhs_j

            # Sample a_j from its posterior normal distribution
            marker_effects[j] = np.random.normal(mean_aj, np.sqrt(var_post_aj))

            # Update residuals
            residuals = residual_j - M_centered[:, j] * marker_effects[j]

        # 4. Store samples after burn-in
        if i >= burn_in:
            store_idx = i - burn_in
            intercept_samples[store_idx] = intercept
            marker_effects_samples[store_idx, :] = marker_effects
            var_e_samples[store_idx] = var_e
            var_aj_samples[store_idx, :] = var_aj

    # --- Calculate Posterior Means ---
    intercept_mean = y_mean
    marker_effects_mean = np.mean(marker_effects_samples, axis=0)
    # var_e_mean = np.mean(var_e_samples)
    # var_aj_mean = np.mean(var_aj_samples, axis=0)

    # Calculate GEBVs using posterior mean effects
    gebvs_mean = M_centered @ marker_effects_mean

    # --- Format Output ---
    marker_ids = M_aligned.columns
    marker_effects_series = pd.Series(marker_effects_mean, index=marker_ids, name='MarkerEffects_BayesA')
    gebvs_series = pd.Series(gebvs_mean, index=common_ids, name='GEBV_BayesA')

    return intercept_mean, marker_effects_series, gebvs_series
