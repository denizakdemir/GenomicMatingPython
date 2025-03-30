import pytest
import numpy as np
import pandas as pd

# Import the function to be tested (will be created later)
# from genomic_mating.selection.mc import select_min_coancestry

# Fixture sample_kinship_selection is defined in tests/selection/conftest.py

def calculate_avg_kinship(ids, kinship_matrix):
    """Helper to calculate average kinship for a subset of individuals."""
    if not ids:
        return 0.0
    subset_kinship = kinship_matrix.loc[ids, ids].values
    # Exclude diagonal before averaging
    n = len(ids)
    if n <= 1:
        return 0.0 # Avg kinship is 0 for one individual
    # Sum off-diagonal elements and divide by n*(n-1)
    avg_k = (np.sum(subset_kinship) - np.sum(np.diag(subset_kinship))) / (n * (n - 1))
    return avg_k

# Test function for Minimum Coancestry selection
# @pytest.mark.skip(reason="Min Coancestry function not yet implemented")
def test_select_min_coancestry(sample_kinship_selection):
    """Test selection based on minimizing average coancestry."""
    kinship = sample_kinship_selection
    all_parents = kinship.index.tolist()
    n_select = 3 # Select 3 parents

    # Manual calculation using greedy removal:
    # Initial set: ['Ind1', 'Ind2', 'Ind3', 'Ind4', 'Ind5']
    # Avg Kinship: (Sum(all off-diag)) / (5*4)
    # Off-diag sum = 2 * (0.05+0.1+0.0+0.15 + 0.0+0.2+0.05 + 0.1+0.2 + 0.0) = 2 * (0.3 + 0.25 + 0.3 + 0.0) = 2 * 0.85 = 1.7
    # Initial Avg Kinship = 1.7 / 20 = 0.085

    # Remove Ind1: Remaining ['Ind2', 'Ind3', 'Ind4', 'Ind5']
    # Off-diag sum = 2 * (0.0+0.2+0.05 + 0.1+0.2 + 0.0) = 2 * (0.25 + 0.3 + 0.0) = 2 * 0.55 = 1.1
    # Avg Kinship = 1.1 / (4*3) = 1.1 / 12 = 0.09167
    # Remove Ind2: Remaining ['Ind1', 'Ind3', 'Ind4', 'Ind5']
    # Off-diag sum = 2 * (0.1+0.0+0.15 + 0.1+0.2 + 0.0) = 2 * (0.25 + 0.3 + 0.0) = 2 * 0.55 = 1.1
    # Avg Kinship = 1.1 / 12 = 0.09167
    # Remove Ind3: Remaining ['Ind1', 'Ind2', 'Ind4', 'Ind5']
    # Off-diag sum = 2 * (0.05+0.0+0.15 + 0.2+0.05 + 0.0) = 2 * (0.2 + 0.25 + 0.0) = 2 * 0.45 = 0.9
    # Avg Kinship = 0.9 / 12 = 0.075
    # Remove Ind4: Remaining ['Ind1', 'Ind2', 'Ind3', 'Ind5']
    # Off-diag sum = 2 * (0.05+0.1+0.15 + 0.0+0.05 + 0.2) = 2 * (0.3 + 0.05 + 0.2) = 2 * 0.55 = 1.1
    # Avg Kinship = 1.1 / 12 = 0.09167
    # Remove Ind5: Remaining ['Ind1', 'Ind2', 'Ind3', 'Ind4']
    # Off-diag sum = 2 * (0.05+0.1+0.0 + 0.0+0.2 + 0.1) = 2 * (0.15 + 0.2 + 0.1) = 2 * 0.45 = 0.9
    # Avg Kinship = 0.9 / 12 = 0.075
    # -> Removing Ind3 or Ind5 results in the lowest avg kinship (0.075). Let's remove Ind3.

    # Remaining: ['Ind1', 'Ind2', 'Ind4', 'Ind5']
    # Avg Kinship = 0.075
    # Remove Ind1: Remaining ['Ind2', 'Ind4', 'Ind5']
    # Off-diag sum = 2 * (0.2+0.05 + 0.0) = 2 * 0.25 = 0.5
    # Avg Kinship = 0.5 / (3*2) = 0.5 / 6 = 0.0833
    # Remove Ind2: Remaining ['Ind1', 'Ind4', 'Ind5']
    # Off-diag sum = 2 * (0.0+0.15 + 0.0) = 2 * 0.15 = 0.3
    # Avg Kinship = 0.3 / 6 = 0.05
    # Remove Ind4: Remaining ['Ind1', 'Ind2', 'Ind5']
    # Off-diag sum = 2 * (0.05+0.15 + 0.05) = 2 * (0.2 + 0.05) = 2 * 0.25 = 0.5
    # Avg Kinship = 0.5 / 6 = 0.0833
    # Remove Ind5: Remaining ['Ind1', 'Ind2', 'Ind4']
    # Off-diag sum = 2 * (0.05+0.0 + 0.2) = 2 * (0.05 + 0.2) = 2 * 0.25 = 0.5
    # Avg Kinship = 0.5 / 6 = 0.0833
    # -> Removing Ind2 results in the lowest avg kinship (0.05).

    # Final set (n=3): ['Ind1', 'Ind4', 'Ind5']
    expected_selection = ['Ind1', 'Ind4', 'Ind5']

    try:
        # Import function inside test
        from genomic_mating.selection.mc import select_min_coancestry

        selected_ids = select_min_coancestry(
            kinship=kinship,
            n_select=n_select
        )

        assert isinstance(selected_ids, list), "Output should be a list"
        assert len(selected_ids) == n_select, "Incorrect number of individuals selected"
        # Sort both lists before comparing sets to handle potential order differences
        assert set(selected_ids) == set(expected_selection), "Selected set does not match expected"

        # Verify the average kinship of the selected set
        avg_k_selected = calculate_avg_kinship(selected_ids, kinship)
        avg_k_expected = calculate_avg_kinship(expected_selection, kinship)
        assert np.isclose(avg_k_selected, avg_k_expected), "Avg kinship of selected set mismatch"
        print(f"\nSelected Set: {sorted(selected_ids)}, Avg Kinship: {avg_k_selected:.4f}")

    except NameError:
         pytest.skip("Function 'select_min_coancestry' not yet implemented.")
    except Exception as e:
        pytest.fail(f"Function raised unexpected exception: {e}")

# TODO: Add tests for edge cases (n_select = n_total, n_select = 1, n_select = 0)
# TODO: Add tests for invalid n_select values
