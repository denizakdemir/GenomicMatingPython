import pytest
import numpy as np
import pandas as pd

# Import the function to be tested
from genomic_mating.selection.selectors import select_by_truncation
# Import the index selection function
from genomic_mating.selection.selectors import select_by_index

# Fixture for sample GEBVs
@pytest.fixture(scope="module")
def sample_gebvs_selection():
    ids = ['Ind1', 'Ind2', 'Ind3', 'Ind4', 'Ind5', 'Ind6']
    gebvs = np.array([1.5, -0.5, 2.0, 0.0, 1.8, -1.0])
    return pd.Series(gebvs, index=ids, name='GEBV_TraitX')

# --- Tests for Truncation Selection ---

# @pytest.mark.skip(reason="Truncation selection function not yet implemented") # Unskip test
@pytest.mark.parametrize(
    "n_select, expected_ids",
    [
        (3, ['Ind3', 'Ind5', 'Ind1']), # Select top 3
        (1, ['Ind3']),                # Select top 1
        (6, ['Ind3', 'Ind5', 'Ind1', 'Ind4', 'Ind2', 'Ind6']), # Select all (order matters)
        (0, []),                      # Select none
    ]
)
def test_select_by_truncation(sample_gebvs_selection, n_select, expected_ids):
    """Test truncation selection based on GEBVs."""
    try:
        selected_individuals = select_by_truncation(
            gebvs=sample_gebvs_selection,
            n_select=n_select
        )
        assert isinstance(selected_individuals, list), "Output should be a list"
        assert selected_individuals == expected_ids, f"Mismatch for n_select={n_select}"

    # except NameError: # Function should exist now
    #      pytest.skip("Function 'select_by_truncation' not yet implemented.")
    except Exception as e:
        pytest.fail(f"Function raised unexpected exception: {e}")
    # pass # Remove pass

# @pytest.mark.skip(reason="Truncation selection function not yet implemented") # Unskip test
def test_select_by_truncation_fraction(sample_gebvs_selection):
    """Test truncation selection using a fraction."""
    # Select top 50% (3 out of 6)
    fraction = 0.5
    expected_ids = ['Ind3', 'Ind5', 'Ind1']
    try:
        selected_individuals = select_by_truncation(
            gebvs=sample_gebvs_selection,
            fraction_select=fraction
        )
        assert isinstance(selected_individuals, list), "Output should be a list"
        assert selected_individuals == expected_ids, f"Mismatch for fraction_select={fraction}"
    # except NameError: # Function should exist now
    #      pytest.skip("Function 'select_by_truncation' not yet implemented.")
    except Exception as e:
        pytest.fail(f"Function raised unexpected exception: {e}")
    # pass # Remove pass

# @pytest.mark.skip(reason="Truncation selection function not yet implemented") # Unskip test
def test_select_by_truncation_errors(sample_gebvs_selection):
    """Test error handling in truncation selection."""
    try:
        # Test providing both n_select and fraction_select
        with pytest.raises(ValueError, match="Only one of 'n_select' or 'fraction_select'"):
            select_by_truncation(gebvs=sample_gebvs_selection, n_select=2, fraction_select=0.5)

        # Test providing neither n_select nor fraction_select
        with pytest.raises(ValueError, match="Either 'n_select' or 'fraction_select' must be provided"):
            select_by_truncation(gebvs=sample_gebvs_selection)

        # Test invalid n_select
        with pytest.raises(ValueError, match="'n_select' must be a non-negative integer"):
            select_by_truncation(gebvs=sample_gebvs_selection, n_select=-1)
        with pytest.raises(TypeError): # n_select must be integer
             select_by_truncation(gebvs=sample_gebvs_selection, n_select=2.5)

        # Test invalid fraction_select
        with pytest.raises(ValueError, match="'fraction_select' must be between 0 and 1"):
            select_by_truncation(gebvs=sample_gebvs_selection, fraction_select=1.5)
        with pytest.raises(ValueError, match="'fraction_select' must be between 0 and 1"):
             select_by_truncation(gebvs=sample_gebvs_selection, fraction_select=-0.1)

    # except NameError: # Function should exist now
    #      pytest.skip("Function 'select_by_truncation' not yet implemented.")
    except Exception as e:
        pytest.fail(f"Function raised unexpected exception during error tests: {e}")
    # pass # Remove pass


# --- Tests for Index Selection ---

# Fixture for multi-trait GEBVs
@pytest.fixture(scope="module")
def sample_multitrait_gebvs():
    ids = ['Ind1', 'Ind2', 'Ind3', 'Ind4', 'Ind5', 'Ind6']
    data = {
        'TraitX': [1.5, -0.5, 2.0, 0.0, 1.8, -1.0], # Same as sample_gebvs_selection
        'TraitY': [0.5,  1.0, -0.2, 1.5, 0.8,  0.1]
    }
    return pd.DataFrame(data, index=ids)

# Fixture for economic weights
@pytest.fixture(scope="module")
def sample_weights():
    # Example weights: TraitX is twice as important as TraitY
    return pd.Series({'TraitX': 2.0, 'TraitY': 1.0})

# Expected index values and selection order
@pytest.fixture(scope="module")
def expected_index_selection(sample_multitrait_gebvs, sample_weights):
    # Index = wX*GEBV_X + wY*GEBV_Y
    # Ind1: 2*1.5 + 1*0.5 = 3.5
    # Ind2: 2*(-0.5) + 1*1.0 = 0.0
    # Ind3: 2*2.0 + 1*(-0.2) = 3.8
    # Ind4: 2*0.0 + 1*1.5 = 1.5
    # Ind5: 2*1.8 + 1*0.8 = 4.4
    # Ind6: 2*(-1.0) + 1*0.1 = -1.9
    # Order: Ind5 (4.4), Ind3 (3.8), Ind1 (3.5), Ind4 (1.5), Ind2 (0.0), Ind6 (-1.9)
    expected_order = ['Ind5', 'Ind3', 'Ind1', 'Ind4', 'Ind2', 'Ind6']
    return expected_order

# @pytest.mark.skip(reason="Index selection function not yet implemented") # Unskip test
@pytest.mark.parametrize(
    "n_select, expected_rank_slice",
    [
        (3, slice(0, 3)), # Select top 3 -> Ind5, Ind3, Ind1
        (1, slice(0, 1)), # Select top 1 -> Ind5
        (6, slice(0, 6)), # Select all
        (0, slice(0, 0)), # Select none
    ]
)
def test_select_by_index(sample_multitrait_gebvs, sample_weights, expected_index_selection, n_select, expected_rank_slice):
    """Test selection based on a weighted index."""
    try:
        selected_individuals = select_by_index(
            gebv_df=sample_multitrait_gebvs,
            weights=sample_weights,
            n_select=n_select
        )
        expected_ids = expected_index_selection[expected_rank_slice]
        assert isinstance(selected_individuals, list), "Output should be a list"
        assert selected_individuals == expected_ids, f"Mismatch for n_select={n_select}"

    # except NameError: # Function should exist now
    #      pytest.skip("Function 'select_by_index' not yet implemented.")
    except Exception as e:
        pytest.fail(f"Function raised unexpected exception: {e}")
    # pass # Remove pass

def test_select_by_index_fraction(sample_multitrait_gebvs, sample_weights, expected_index_selection):
    """Test index selection using a fraction."""
    # Select top 50% (3 out of 6)
    fraction = 0.5
    expected_ids = expected_index_selection[:3] # Top 3 based on index rank

    try:
        selected_individuals = select_by_index(
            gebv_df=sample_multitrait_gebvs,
            weights=sample_weights,
            fraction_select=fraction
        )
        assert isinstance(selected_individuals, list), "Output should be a list"
        assert selected_individuals == expected_ids, f"Mismatch for fraction_select={fraction}"

    except Exception as e:
        pytest.fail(f"Function raised unexpected exception for index fraction selection: {e}")


def test_select_by_index_missing_data(sample_multitrait_gebvs, sample_weights, expected_index_selection):
    """Test index selection with misaligned/missing traits or weights."""
    n_select = 3
    expected_ids = expected_index_selection[:n_select] # Top 3: Ind5, Ind3, Ind1

    # Case 1: Extra weight not in GEBVs
    weights_extra = sample_weights.copy()
    weights_extra['TraitZ'] = 0.5
    try:
        selected_extra_w = select_by_index(sample_multitrait_gebvs, weights_extra, n_select=n_select)
        assert selected_extra_w == expected_ids, "Mismatch when weights have extra trait"
    except Exception as e:
        pytest.fail(f"Failed with extra weight: {e}")

    # Case 2: Extra GEBV trait not in weights
    gebv_extra = sample_multitrait_gebvs.copy()
    gebv_extra['TraitZ'] = np.random.rand(len(gebv_extra))
    try:
        selected_extra_gebv = select_by_index(gebv_extra, sample_weights, n_select=n_select)
        assert selected_extra_gebv == expected_ids, "Mismatch when GEBVs have extra trait"
    except Exception as e:
        pytest.fail(f"Failed with extra GEBV trait: {e}")

    # Case 3: No common traits
    weights_no_common = pd.Series({'TraitA': 1.0, 'TraitB': 1.0})
    with pytest.raises(ValueError, match="No common traits found"):
        select_by_index(sample_multitrait_gebvs, weights_no_common, n_select=n_select)


def test_select_by_index_non_numeric_weights(sample_multitrait_gebvs):
    """Test index selection with non-numeric weights."""
    weights_non_numeric = pd.Series({'TraitX': 'high', 'TraitY': 'low'})
    with pytest.raises(TypeError): # Expect TypeError from dot product
        select_by_index(sample_multitrait_gebvs, weights_non_numeric, n_select=3)


# TODO: Add tests for fraction_select with index - Covered.
# TODO: Add tests for missing weights or GEBVs - Covered.
# TODO: Add tests for non-numeric weights - Covered.
