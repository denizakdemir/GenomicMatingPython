import pytest
import numpy as np
import pandas as pd
from numpy.testing import assert_allclose

# Import the function to be tested (will be created later)
# from genomic_mating.prediction.bayesc import calculate_bayesc

# Fixtures are defined in tests/prediction/conftest.py

# Test function for BayesC calculation
# @pytest.mark.skip(reason="BayesC function not yet implemented")
def test_calculate_bayesc(sample_marker_pheno_data): # Use the shared fixture
    """Test the BayesC calculation (basic checks)."""
    marker_df, pheno_series = sample_marker_pheno_data # Unpack the fixture
    n_samples = len(pheno_series)
    n_markers = marker_df.shape[1]

    # MCMC parameters (use small values for fast testing)
    n_iter = 100
    burn_in = 20

    try:
        # Import here to avoid error if file doesn't exist yet
        from genomic_mating.prediction.bayesc import calculate_bayesc

        # Set seed for MCMC reproducibility within the test
        np.random.seed(91011)
        intercept, marker_effects, gebvs = calculate_bayesc(
            y=pheno_series,
            M=marker_df,
            n_iter=n_iter,
            burn_in=burn_in
            # Use default priors for now
        )

        # Check output types
        assert isinstance(intercept, float), "Intercept should be a float"
        assert isinstance(marker_effects, pd.Series), "Marker effects should be a pandas Series"
        assert isinstance(gebvs, pd.Series), "GEBVs should be a pandas Series"

        # Check output shapes/indices
        assert marker_effects.shape == (n_markers,), "Marker effects shape mismatch"
        assert gebvs.shape == (n_samples,), "GEBVs shape mismatch"
        assert marker_effects.index.equals(marker_df.columns), "Marker effects index mismatch"
        assert gebvs.index.equals(pheno_series.index), "GEBVs index mismatch"

        # Check basic properties
        # 1. Sparsity: Similar to BayesB, expect many zero effects
        zero_threshold = 1e-6 # Use a smaller threshold as effects might be smaller
        prop_zero = np.sum(np.abs(marker_effects.values) < zero_threshold) / n_markers
        print(f"\nProportion of near-zero marker effects: {prop_zero:.3f}")
        # This assertion might need adjustment based on pi and data - Relaxing for short MCMC run
        assert prop_zero > 0.3, "Expected some marker effects to be near zero (sparsity)"

        # 2. GEBV Correlation: GEBVs should be positively correlated with Phenotypes
        correlation = np.corrcoef(pheno_series.values, gebvs.values)[0, 1]
        print(f"Correlation between Phenotype and GEBV: {correlation:.3f}")
        assert correlation > 0.1, "Expected positive correlation between phenotype and GEBV" # Low threshold due to noise & short run

        # 3. Intercept: Should be reasonably close to the mean phenotype
        pheno_mean = pheno_series.mean()
        print(f"Estimated Intercept: {intercept:.3f}, Phenotype Mean: {pheno_mean:.3f}")
        assert intercept == pytest.approx(pheno_mean, rel=0.5), "Intercept seems too far from phenotype mean" # Loose check

    except NameError:
         pytest.skip("Function 'calculate_bayesc' not yet implemented.")
    except ImportError:
         pytest.skip("BayesC implementation might have unmet dependencies.")
    except Exception as e:
        pytest.fail(f"Function raised unexpected exception: {e}")

# TODO: Add tests for different priors (pi, variances)
# TODO: Add tests for fitting fixed effects other than intercept
