import pytest
import numpy as np
import pandas as pd

# Import the function to be tested
from genomic_mating.optimization.multi_objective import non_dominated_sort

# Fixture for sample objective values (lower is better for all objectives)
@pytest.fixture(scope="module")
def sample_objectives():
    ids = ['Sol1', 'Sol2', 'Sol3', 'Sol4', 'Sol5', 'Sol6', 'Sol7']
    # Two objectives, Obj1 and Obj2
    data = {
        'Obj1': [1.0, 2.0, 3.0, 1.5, 2.5, 3.5, 2.0],
        'Obj2': [4.0, 3.0, 2.0, 3.5, 2.5, 1.5, 3.0]
    }
    # Sol1: (1.0, 4.0) -> Front 1
    # Sol2: (2.0, 3.0) -> Front 1 (Dominates Sol7)
    # Sol3: (3.0, 2.0) -> Front 1
    # Sol4: (1.5, 3.5) -> Front 1 (Dominated by Sol1 on Obj2, but not Obj1)
    # Sol5: (2.5, 2.5) -> Front 1 (Dominated by Sol2 on Obj2, but not Obj1)
    # Sol6: (3.5, 1.5) -> Front 1
    # Sol7: (2.0, 3.0) -> Duplicate of Sol2, should be handled or ignored depending on implementation

    # Let's adjust slightly for clearer fronts:
    # Sol1 (1, 4) F1
    # Sol2 (2, 3) F1
    # Sol3 (3, 2) F1
    # Sol4 (4, 1) F1
    # Sol5 (2.5, 3.5) F2 (Dominated by Sol2)
    # Sol6 (3.5, 2.5) F2 (Dominated by Sol3)
    # Sol7 (5, 5) F3 (Dominated by all F1)
    ids = ['S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7']
    data = {
        'Obj1': [1, 2, 3, 4, 2.5, 3.5, 5],
        'Obj2': [4, 3, 2, 1, 3.5, 2.5, 5]
    }
    return pd.DataFrame(data, index=ids)

# Expected Pareto fronts (list of lists of IDs)
@pytest.fixture(scope="module")
def expected_fronts():
    # Front 1: Non-dominated solutions
    front1 = ['S1', 'S2', 'S3', 'S4']
    # Front 2: Dominated only by Front 1 solutions
    front2 = ['S5', 'S6']
    # Front 3: Dominated by Front 1 and/or Front 2 solutions
    front3 = ['S7']
    # The function should return a list of sets/lists for each front
    return [set(front1), set(front2), set(front3)]


# @pytest.mark.skip(reason="Non-dominated sort function not yet implemented") # Unskip test
def test_non_dominated_sort(sample_objectives, expected_fronts):
    """Test the non-dominated sorting algorithm."""
    try:
        # Assuming lower values are better for all objectives
        calculated_fronts = non_dominated_sort(objective_values=sample_objectives)

        assert isinstance(calculated_fronts, list), "Output should be a list of fronts"
        assert len(calculated_fronts) == len(expected_fronts), "Incorrect number of fronts found"

        # Convert calculated fronts (lists of IDs) to sets for comparison
        calculated_fronts_sets = [set(front) for front in calculated_fronts]

        # Compare each front
        for i in range(len(expected_fronts)):
            assert calculated_fronts_sets[i] == expected_fronts[i], f"Mismatch in Front {i+1}"

    # except NameError: # Function should exist now
    #      pytest.skip("Function 'non_dominated_sort' not yet implemented.")
    except Exception as e:
        pytest.fail(f"Function raised unexpected exception: {e}")
    # pass # Remove pass

# Fixture with duplicate objective values
@pytest.fixture(scope="module")
def sample_objectives_duplicates():
    ids = ['S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8'] # Add S8
    data = {
        'Obj1': [1, 2, 3, 4, 2.5, 3.5, 5, 2], # S8 has same Obj1 as S2
        'Obj2': [4, 3, 2, 1, 3.5, 2.5, 5, 3]  # S8 has same Obj2 as S2
    }
    return pd.DataFrame(data, index=ids)

# Expected fronts with duplicates
@pytest.fixture(scope="module")
def expected_fronts_duplicates():
    # S8 is identical to S2, should be on the same front (F1)
    front1 = ['S1', 'S2', 'S3', 'S4', 'S8']
    front2 = ['S5', 'S6']
    front3 = ['S7']
    return [set(front1), set(front2), set(front3)]

def test_non_dominated_sort_duplicates(sample_objectives_duplicates, expected_fronts_duplicates):
    """Test non-dominated sorting with duplicate objective vectors."""
    try:
        calculated_fronts = non_dominated_sort(objective_values=sample_objectives_duplicates)
        assert len(calculated_fronts) == len(expected_fronts_duplicates), "Incorrect number of fronts (duplicates)"
        calculated_fronts_sets = [set(front) for front in calculated_fronts]
        for i in range(len(expected_fronts_duplicates)):
            assert calculated_fronts_sets[i] == expected_fronts_duplicates[i], f"Mismatch in Front {i+1} (duplicates)"
    except Exception as e:
        pytest.fail(f"Function raised unexpected exception with duplicates: {e}")


# Fixture for 3 objectives
@pytest.fixture(scope="module")
def sample_objectives_3d():
    ids = ['P1', 'P2', 'P3', 'P4', 'P5', 'P6']
    data = {
        'Obj1': [1, 2, 1, 3, 2, 4], # Lower is better
        'Obj2': [4, 2, 3, 1, 3, 2], # Lower is better
        'Obj3': [2, 3, 5, 4, 4, 1]  # Lower is better
    }
    # P1: (1, 4, 2) -> F1
    # P2: (2, 2, 3) -> F1
    # P3: (1, 3, 5) -> F1 (Not dominated by P1)
    # P4: (3, 1, 4) -> F1
    # P5: (2, 3, 4) -> F2 (Dominated by P2)
    # P6: (4, 2, 1) -> F1
    return pd.DataFrame(data, index=ids)

# Expected fronts for 3 objectives
@pytest.fixture(scope="module")
def expected_fronts_3d():
    front1 = ['P1', 'P2', 'P3', 'P4', 'P6']
    front2 = ['P5']
    return [set(front1), set(front2)]

def test_non_dominated_sort_3d(sample_objectives_3d, expected_fronts_3d):
    """Test non-dominated sorting with three objectives."""
    try:
        calculated_fronts = non_dominated_sort(objective_values=sample_objectives_3d)
        assert len(calculated_fronts) == len(expected_fronts_3d), "Incorrect number of fronts (3D)"
        calculated_fronts_sets = [set(front) for front in calculated_fronts]
        for i in range(len(expected_fronts_3d)):
            assert calculated_fronts_sets[i] == expected_fronts_3d[i], f"Mismatch in Front {i+1} (3D)"
    except Exception as e:
        pytest.fail(f"Function raised unexpected exception with 3 objectives: {e}")


def test_non_dominated_sort_empty():
    """Test non-dominated sorting with empty input."""
    empty_df = pd.DataFrame()
    try:
        calculated_fronts = non_dominated_sort(objective_values=empty_df)
        assert calculated_fronts == [], "Expected empty list for empty input"
    except Exception as e:
        pytest.fail(f"Function raised unexpected exception with empty input: {e}")


# TODO: Add tests for cases with duplicate solutions - Covered.
# TODO: Add tests for cases with more objectives - Covered.
# TODO: Add tests for empty input - Covered.

def test_non_dominated_sort_maximization():
    """Test non-dominated sorting with a mix of min/max objectives."""
    ids = ['A', 'B', 'C', 'D', 'E']
    data = {
        'Yield':   [10, 12, 11, 13, 12], # Maximize
        'Disease': [ 3,  2,  4,  1,  2]  # Minimize
    }
    objectives = pd.DataFrame(data, index=ids)
    # A: (10, 3)
    # B: (12, 2) -> F1 (Dominates E)
    # C: (11, 4)
    # D: (13, 1) -> F1
    # E: (12, 2) -> Duplicate of B

    # Transformed for minimization: (-10, 3), (-12, 2), (-11, 4), (-13, 1), (-12, 2)
    # F1: (-13, 1) -> D
    # F2: (-12, 2) -> B, E (Dominated by D)
    # F3: (-11, 4) -> C (Dominated by D, B, E)
    # F3: (-10, 3) -> A (Dominated by D, B, E)

    expected_fronts = [set(['D']), set(['B', 'E']), set(['A', 'C'])] # Corrected expected fronts

    try:
        calculated_fronts = non_dominated_sort(
            objective_values=objectives,
            maximize_objectives=['Yield'] # Specify Yield to be maximized
        )
        assert len(calculated_fronts) == len(expected_fronts), "Incorrect number of fronts (max)"
        calculated_fronts_sets = [set(front) for front in calculated_fronts]
        for i in range(len(expected_fronts)):
            assert calculated_fronts_sets[i] == expected_fronts[i], f"Mismatch in Front {i+1} (max)"
    except Exception as e:
        pytest.fail(f"Function raised unexpected exception with maximization: {e}")


# TODO: Add tests for objectives where higher is better (requires transformation) - Covered.
