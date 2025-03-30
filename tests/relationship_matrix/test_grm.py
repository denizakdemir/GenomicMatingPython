import pytest
import numpy as np
import pandas as pd
from numpy.testing import assert_allclose

# Assume the function will be in this location
from genomic_mating.relationship_matrix.grm import calculate_grm_vanraden1

@pytest.fixture(scope="module")
def sample_genotypes():
    """A simple genotype matrix (Individuals x Markers) coded 0, 1, 2."""
    data = {
        "m1": [2, 1, 0],
        "m2": [1, 0, 2],
        "m3": [0, 2, 1],
        "m4": [2, 2, 1],
    }
    index = pd.Index(["Ind1", "Ind2", "Ind3"], name="SampleID")
    df = pd.DataFrame(data, index=index).astype(np.int32)
    df.columns.name = "MarkerID"
    return df

@pytest.fixture(scope="module")
def expected_grm_vanraden1(sample_genotypes):
    """Expected GRM using VanRaden Method 1 for the sample_genotypes."""
    M = sample_genotypes.values # Genotype matrix (n x m)
    n, m = M.shape

    # Calculate allele frequencies (p) for the allele coded 1 or 2
    p = np.sum(M, axis=0) / (2 * n)

    # Calculate matrix P (2 * p for each marker)
    P = np.tile(2 * p, (n, 1))

    # Calculate matrix Z = M - P
    Z = M - P

    # Calculate the denominator k = 2 * sum(p_i * (1 - p_i))
    k = 2 * np.sum(p * (1 - p))

    if k == 0:
        # Handle case with no variation (though unlikely with this data)
        expected_G = np.zeros((n, n))
    else:
        # Calculate GRM: G = Z Z^T / k
        expected_G = (Z @ Z.T) / k

    # Create DataFrame with appropriate labels
    grm_df = pd.DataFrame(expected_G, index=sample_genotypes.index, columns=sample_genotypes.index)
    return grm_df

def test_calculate_grm_vanraden1(sample_genotypes, expected_grm_vanraden1):
    """Test GRM calculation using VanRaden Method 1."""
    # Placeholder: The actual function needs to be implemented
    # calculated_grm = calculate_grm_vanraden1(sample_genotypes)

    # Call the function
    try:
        calculated_grm = calculate_grm_vanraden1(sample_genotypes)

        assert isinstance(calculated_grm, pd.DataFrame), "Output should be a pandas DataFrame"
        assert calculated_grm.shape == (3, 3), "GRM shape should be (n_individuals, n_individuals)"
        assert calculated_grm.index.equals(expected_grm_vanraden1.index), "GRM index should match sample IDs"
        assert calculated_grm.columns.equals(expected_grm_vanraden1.columns), "GRM columns should match sample IDs"

        # Use numpy.testing.assert_allclose for comparing floating-point matrices
        assert_allclose(calculated_grm.values, expected_grm_vanraden1.values, rtol=1e-5, atol=1e-8)

    # except NameError: # Remove this as function should exist now
    #      pytest.skip("Function 'calculate_grm_vanraden1' not yet implemented.")
    except Exception as e:
        pytest.fail(f"Function raised unexpected exception: {e}")


@pytest.fixture(scope="module")
def genotypes_no_variance():
    """Genotype matrix with no variance (all heterozygous)."""
    data = {
        "m1": [1, 1, 1],
        "m2": [1, 1, 1],
        "m3": [1, 1, 1],
    }
    index = pd.Index(["IndA", "IndB", "IndC"], name="SampleID")
    df = pd.DataFrame(data, index=index).astype(np.int32)
    df.columns.name = "MarkerID"
    return df

def test_calculate_grm_no_variance(genotypes_no_variance):
    """Test GRM calculation when there is no variance (k=0)."""
    n = genotypes_no_variance.shape[0]
    expected_zeros = pd.DataFrame(
        np.zeros((n, n)),
        index=genotypes_no_variance.index,
        columns=genotypes_no_variance.index
    )

    try:
        # Expect a warning print and a zero matrix
        calculated_grm = calculate_grm_vanraden1(genotypes_no_variance)

        assert isinstance(calculated_grm, pd.DataFrame), "Output should be a pandas DataFrame"
        assert calculated_grm.shape == (n, n), "GRM shape should be (n_individuals, n_individuals)"
        assert calculated_grm.index.equals(expected_zeros.index), "GRM index should match sample IDs"
        assert calculated_grm.columns.equals(expected_zeros.columns), "GRM columns should match sample IDs"
        assert_allclose(calculated_grm.values, expected_zeros.values, rtol=1e-5, atol=1e-8)

    except Exception as e:
        pytest.fail(f"Function raised unexpected exception for no variance case: {e}")


# TODO: Add tests for missing data if handled by the function
# TODO: Add tests for different input data types if necessary
