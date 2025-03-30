# tests/prediction/conftest.py
import pytest
import pytest
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

@pytest.fixture(scope="module")
def base_phenotypes():
    """Base phenotype fixture used by Bayes tests."""
    n_samples = 50
    np.random.seed(50)
    ids = [f'Ind{i+1}' for i in range(n_samples)]
    true_intercept = 10.0
    # Simulate base phenotypes around the intercept
    pheno = true_intercept + np.random.normal(0, 2, n_samples)
    return pd.Series(pheno, index=ids, name='TraitB')

@pytest.fixture(scope="module")
def sample_marker_pheno_data(base_phenotypes):
    """
    Generate markers and final phenotypes based on base_phenotypes.
    Returns a tuple: (marker_df, pheno_series)
    """
    n_samples = len(base_phenotypes)
    n_markers = 100 # More markers
    np.random.seed(51)
    ids = base_phenotypes.index
    # Simulate markers (0, 1, 2)
    markers = np.random.randint(0, 3, size=(n_samples, n_markers))
    # Simulate sparse true effects for phenotype generation
    true_effects = np.zeros(n_markers)
    n_causal = 10 # Assume 10 markers have effects
    causal_indices = np.random.choice(n_markers, n_causal, replace=False)
    true_effects[causal_indices] = np.random.normal(0, 0.5, n_causal)
    # Add genetic component to phenotypes
    genetic_value = markers @ true_effects
    pheno_final = base_phenotypes + genetic_value
    pheno_final.name = 'TraitB_Sim' # Rename to reflect simulation
    # Return markers and the updated phenotypes
    marker_df = pd.DataFrame(markers, index=ids, columns=[f'M{i+1}' for i in range(n_markers)])
    return marker_df, pheno_final

@pytest.fixture(scope="module")
def sample_data_prediction(sample_marker_pheno_data):
    """
    Provides split data (train/test) for prediction model tests.
    Returns a tuple: (X_train, y_train, X_test, y_test)
    """
    marker_df, pheno_series = sample_marker_pheno_data
    X = marker_df.values
    y = pheno_series.values

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42 # Use a fixed random state for reproducibility
    )
    return X_train, y_train, X_test, y_test
