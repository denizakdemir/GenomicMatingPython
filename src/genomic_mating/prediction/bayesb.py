# src/genomic_mating/prediction/bayesb.py
"""Bayesian Ridge Regression B (BayesB) for genomic prediction."""

import numpy as np
import pandas as pd
from typing import Tuple, Optional
from tqdm.auto import trange # Progress bar

# Placeholder for a more robust implementation
# This initial version will be simplified

def calculate_bayesb(
    y: pd.Series,
    M: pd.DataFrame,
    n_iter: int = 1500,
    burn_in: int = 500,
    pi: float = 0.95, # Prior probability of marker having zero effect
    var_e_prior_scale: float = 0.1,
    var_e_prior_df: float = 3.0,
    var_a_prior_scale: float = 0.1,
    var_a_prior_df: float = 3.0,
    random_seed: Optional[int] = None
) -> Tuple[float, pd.Series, pd.Series]:
    """
    Calculates intercept, marker effects, and GEBVs using BayesB Regression.

    Uses a Gibbs sampler. Assumes the model y = intercept + sum(M_j*a_j*delta_j) + e.
    This is a simplified implementation for demonstration.

    Args:
        y (pd.Series): Series of phenotypes, indexed by individual IDs.
        M (pd.DataFrame): Marker genotype matrix (individuals x markers), indexed by
                          individual IDs. Markers should ideally be centered.
        n_iter (int): Total number of MCMC iterations.
        burn_in (int): Number of initial iterations to discard (burn-in).
        pi (float): Prior probability that a marker has zero effect.
        var_e_prior_scale (float): Scale parameter for the scaled inverse chi-squared prior of var_e.
        var_e_prior_df (float): Degrees of freedom for the scaled inverse chi-squared prior of var_e.
        var_a_prior_scale (float): Scale parameter for the scaled inverse chi-squared prior of var_a.
        var_a_prior_df (float): Degrees of freedom for the scaled inverse chi-squared prior of var_a.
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
    if not (0 < pi < 1):
        raise ValueError("'pi' must be between 0 and 1.")
    if n_iter <= 0 or burn_in < 0 or burn_in >= n_iter:
        raise ValueError("Invalid MCMC parameters (n_iter, burn_in).")

    # --- Data Alignment & Preparation ---
    common_ids = y.index.intersection(M.index)
    if len(common_ids) == 0:
        raise ValueError("No common individuals found between phenotypes and marker matrix.")

    y_aligned = y.loc[common_ids]
    M_aligned = M.loc[common_ids]

    n_samples = len(y_aligned)
    n_markers = M_aligned.shape[1]

    # Center y and M (important for Gibbs sampler stability)
    y_mean = y_aligned.mean()
    y_centered = y_aligned.values - y_mean
    M_mean = M_aligned.mean(axis=0)
    M_centered = M_aligned.values - M_mean.values # Broadcasting

    # --- Initialization ---
    intercept = y_mean # Initialize intercept with mean
    marker_effects = np.zeros(n_markers)
    delta = np.random.binomial(1, 1 - pi, size=n_markers) # Initial delta values (1=effect, 0=no effect)
    marker_effects[delta == 0] = 0 # Ensure initial effects match delta
    var_e = np.var(y_centered) * 0.5 # Initial guess for residual variance
    var_a = np.var(y_centered) * 0.5 / n_markers # Initial guess for marker variance

    # Storage for posterior samples (after burn-in)
    n_store = n_iter - burn_in
    intercept_samples = np.zeros(n_store)
    marker_effects_samples = np.zeros((n_store, n_markers))
    var_e_samples = np.zeros(n_store)
    var_a_samples = np.zeros(n_store)
    pi_samples = np.zeros(n_store) # Store sampled pi if implemented later

    # --- Gibbs Sampler ---
    print("Running BayesB Gibbs Sampler...")
    for i in trange(n_iter):
        # 1. Update Intercept (if not centered, but we centered y)
        # Intercept is implicitly handled by centering y

        # Calculate current residuals
        current_gebv = M_centered @ marker_effects
        residuals = y_centered - current_gebv

        # 2. Sample var_e (Residual Variance)
        scale_e = (np.sum(residuals**2) + var_e_prior_scale * var_e_prior_df)
        df_e = n_samples + var_e_prior_df
        var_e = scale_e / np.random.chisquare(df_e)

        # 3. Sample var_a (Common Marker Effect Variance)
        effects_with_delta = marker_effects[delta == 1]
        n_nonzero = len(effects_with_delta)
        scale_a = (np.sum(effects_with_delta**2) + var_a_prior_scale * var_a_prior_df)
        df_a = n_nonzero + var_a_prior_df
        var_a = scale_a / np.random.chisquare(df_a) if df_a > 0 else var_a_prior_scale # Handle case with no effects

        # 4. Sample Marker Effects (a_j) and Indicators (delta_j)
        for j in range(n_markers):
            # Remove effect of marker j from residuals
            residual_j = residuals + M_centered[:, j] * marker_effects[j]
            M_j = M_centered[:, j]
            MjtMj = np.dot(M_j, M_j)

            # Calculate posterior probability for delta_j = 1
            # Pr(delta=1 | ...) / Pr(delta=0 | ...) = likelihood_ratio * prior_ratio
            # Prior ratio = (1-pi) / pi
            prior_ratio = (1 - pi) / pi

            # Likelihood under delta_j = 1 (effect ~ N(0, var_a))
            rhs_j = np.dot(M_j, residual_j)
            lhs_j = MjtMj + var_e / var_a
            mean_aj = rhs_j / lhs_j
            var_aj = var_e / lhs_j
            # Log-likelihood involves integrating out a_j, related to marginal likelihood
            # Simplified approach: Compare posterior means or use specific BayesB sampling scheme
            # Using a common simplification based on posterior mean magnitude:
            log_lik_ratio = 0.5 * np.log(var_aj / var_e) + 0.5 * (mean_aj**2 / var_aj) # Approximation

            # Probability for delta_j = 1
            prob_delta1_num = np.exp(log_lik_ratio) * (1 - pi)
            prob_delta0_den = pi # Likelihood ratio for delta=0 is 1 (exp(0))
            prob_delta1 = prob_delta1_num / (prob_delta1_num + prob_delta0_den)

            if np.isnan(prob_delta1): prob_delta1 = 1-pi # Handle potential numerical issues

            # Sample delta_j
            delta[j] = np.random.binomial(1, prob_delta1)

            # Sample a_j if delta_j = 1
            if delta[j] == 1:
                marker_effects[j] = np.random.normal(mean_aj, np.sqrt(var_aj))
            else:
                marker_effects[j] = 0.0

            # Update residuals after sampling marker j
            residuals = residual_j - M_centered[:, j] * marker_effects[j]

        # 5. Store samples after burn-in
        if i >= burn_in:
            store_idx = i - burn_in
            intercept_samples[store_idx] = intercept # Store centered intercept (0) + original mean
            marker_effects_samples[store_idx, :] = marker_effects
            var_e_samples[store_idx] = var_e
            var_a_samples[store_idx] = var_a
            # pi_samples[store_idx] = pi # Store if pi is sampled

    # --- Calculate Posterior Means ---
    intercept_mean = y_mean # Since we worked with centered y
    marker_effects_mean = np.mean(marker_effects_samples, axis=0)
    # var_e_mean = np.mean(var_e_samples)
    # var_a_mean = np.mean(var_a_samples)

    # Calculate GEBVs using posterior mean effects
    gebvs_mean = M_centered @ marker_effects_mean

    # --- Format Output ---
    marker_ids = M_aligned.columns
    marker_effects_series = pd.Series(marker_effects_mean, index=marker_ids, name='MarkerEffects_BayesB')
    gebvs_series = pd.Series(gebvs_mean, index=common_ids, name='GEBV_BayesB')

    # Return intercept (original mean), marker effects, and GEBVs (relative to mean)
    return intercept_mean, marker_effects_series, gebvs_series
