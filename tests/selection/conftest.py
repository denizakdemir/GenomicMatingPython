# tests/selection/conftest.py
import pytest
import numpy as np
import pandas as pd

# Fixture for sample Kinship matrix (A/2) - Moved from test_ocs.py
@pytest.fixture(scope="module")
def sample_kinship_selection():
    ids = ['Ind1', 'Ind2', 'Ind3', 'Ind4', 'Ind5']
    # Example symmetric kinship matrix
    kinship = np.array([
        [0.50, 0.05, 0.10, 0.00, 0.15], # Ind1
        [0.05, 0.55, 0.00, 0.20, 0.05], # Ind2 (slightly inbred)
        [0.10, 0.00, 0.50, 0.10, 0.20], # Ind3
        [0.00, 0.20, 0.10, 0.50, 0.00], # Ind4
            [0.15, 0.05, 0.20, 0.00, 0.50]  # Ind5
        ])
    # Use a more descriptive name for shared fixture
    return pd.DataFrame(kinship, index=ids, columns=ids) # Corrected indentation
