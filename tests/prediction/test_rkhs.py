import numpy as np
import pytest
from sklearn.metrics import r2_score

# Import the actual RKHS class
from genomic_mating.prediction.rkhs import RKHS
from sklearn.exceptions import NotFittedError


# Test fixture data is defined in tests/prediction/conftest.py
# It provides sample_data_prediction which returns (X_train, y_train, X_test, y_test)

def test_rkhs_initialization():
    """Test RKHS predictor initialization."""
    model = RKHS(kernel='gaussian', bandwidth=1.0, lambda_reg=0.01)
    assert model.kernel == 'gaussian'
    assert model.bandwidth == 1.0
    assert model.lambda_reg == 0.01
    assert model.alpha_ is None

def test_rkhs_fit(sample_data_prediction):
    """Test RKHS predictor fitting."""
    X_train, y_train, _, _ = sample_data_prediction
    model = RKHS(kernel='gaussian', bandwidth=None, lambda_reg=0.1) # Use default bandwidth calculation if None
    model.fit(X_train, y_train)
    assert model.alpha_ is not None
    assert model.X_train_ is not None
    # Check if alpha has the correct shape (n_samples,)
    assert model.alpha_.shape == (X_train.shape[0],)
    # Check if X_train_ is stored correctly
    assert np.array_equal(model.X_train_, X_train)


def test_rkhs_predict(sample_data_prediction):
    """Test RKHS predictor prediction."""
    X_train, y_train, X_test, y_test = sample_data_prediction
    model = RKHS(kernel='gaussian', lambda_reg=0.1)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    assert predictions is not None
    # Check if predictions have the correct shape (n_test_samples,)
    assert predictions.shape == (X_test.shape[0],)
    # Basic check: predictions should be numeric
    assert np.issubdtype(predictions.dtype, np.number)

    # Now that we have a real implementation, we can check the R2 score.
    # It might not be high with default parameters and simple data,
    # but it should be a valid number.
    r2 = r2_score(y_test, predictions)
    print(f"RKHS R2 score (Gaussian): {r2}")
    # Assert R2 is reasonable (e.g., not extremely negative, indicating major issues)
    # Using a loose lower bound for now. Specific data might allow tighter bounds.
    assert r2 > -5.0


def test_rkhs_predict_without_fit(sample_data_prediction):
    """Test prediction fails with NotFittedError if model is not fitted."""
    _, _, X_test, _ = sample_data_prediction
    model = RKHS()
    # Check that the specific NotFittedError from sklearn.exceptions is raised
    with pytest.raises(NotFittedError, match="This RKHS instance is not fitted yet."):
        model.predict(X_test)

def test_rkhs_different_kernels(sample_data_prediction):
    """Test RKHS with different kernel types."""
    X_train, y_train, X_test, y_test = sample_data_prediction # Correctly unpack y_test

    # Test Gaussian kernel (default or explicit)
    model_gaussian = RKHS(kernel='gaussian', lambda_reg=0.1)
    model_gaussian.fit(X_train, y_train)
    preds_gaussian = model_gaussian.predict(X_test)
    assert preds_gaussian.shape == (X_test.shape[0],)

    # Test Linear kernel
    model_linear = RKHS(kernel='linear', lambda_reg=0.1)
    model_linear.fit(X_train, y_train)
    preds_linear = model_linear.predict(X_test)
    assert preds_linear.shape == (X_test.shape[0],)
    r2_lin = r2_score(y_test, preds_linear)
    print(f"RKHS R2 score (Linear): {r2_lin}")
    assert r2_lin > -5.0

    # Test invalid kernel
    with pytest.raises(ValueError, match="Unsupported kernel type"):
        RKHS(kernel='polynomial')


def test_rkhs_bandwidth_parameter(sample_data_prediction):
    """Test RKHS with explicit bandwidth."""
    X_train, y_train, X_test, _ = sample_data_prediction
    bandwidth = 5.0 # Example bandwidth
    model = RKHS(kernel='gaussian', bandwidth=bandwidth, lambda_reg=0.1)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    assert model.bandwidth == bandwidth
    assert predictions.shape == (X_test.shape[0],)

def test_rkhs_invalid_lambda(sample_data_prediction):
    """Test initialization fails with invalid lambda_reg."""
    X_train, y_train, _, _ = sample_data_prediction
    with pytest.raises(ValueError, match="Regularization parameter lambda_reg must be positive."):
        RKHS(lambda_reg=0)
    with pytest.raises(ValueError, match="Regularization parameter lambda_reg must be positive."):
        RKHS(lambda_reg=-0.1)

def test_rkhs_bandwidth_estimation(sample_data_prediction):
    """Test that bandwidth is estimated when not provided."""
    X_train, y_train, X_test, _ = sample_data_prediction
    model = RKHS(kernel='gaussian', lambda_reg=0.1, bandwidth=None)
    model.fit(X_train, y_train)
    # Check that the internal estimated bandwidth attribute is set
    assert model._bandwidth_estimated is not None
    assert model._bandwidth_estimated > 0
    # Ensure prediction works with estimated bandwidth
    predictions = model.predict(X_test)
    assert predictions.shape == (X_test.shape[0],)


# Add more tests as needed, e.g., for edge cases, different data types.
