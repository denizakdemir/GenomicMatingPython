# tests/simulation/conftest.py
import pytest
import pandas as pd
import numpy as np

@pytest.fixture(scope="module")
def sample_genetic_map():
    """A simple genetic map DataFrame."""
    # Markers M1, M2, M3 on Chr1; M4, M5 on Chr2
    data = {
        'MarkerID': ['M1', 'M2', 'M3', 'M4', 'M5'],
        'chr':      ['1',  '1',  '1',  '2',  '2'],
        'pos_cm':   [0.0, 10.0, 30.0, 5.0, 25.0] # Positions in centiMorgans
    }
    # Ensure correct dtypes
    df = pd.DataFrame(data)
    df['chr'] = df['chr'].astype(str)
    df['pos_cm'] = df['pos_cm'].astype(float)
    df = df.set_index('MarkerID')
    return df

@pytest.fixture(scope="module")
def sim_parental_markers_lg(): # Parental markers matching the map
    """Parental markers matching the sample_genetic_map."""
    ids = ['ParentA', 'ParentB', 'ParentC']
    # Genotypes matching map markers M1-M5
    # ParentA: 0, 1, 2 | 0, 1
    # ParentB: 0, 1, 0 | 2, 1
    # ParentC: 1, 2, 1 | 1, 0
    markers = np.array([
        [0, 1, 2, 0, 1], # ParentA
        [0, 1, 0, 2, 1], # ParentB
        [1, 2, 1, 1, 0]  # ParentC
    ])
    marker_names = ['M1', 'M2', 'M3', 'M4', 'M5']
    return pd.DataFrame(markers, index=ids, columns=marker_names)
