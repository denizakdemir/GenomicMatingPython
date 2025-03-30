import numpy as np
from sklearn.metrics.pairwise import rbf_kernel, linear_kernel, pairwise_distances
from sklearn.exceptions import NotFittedError

class RKHS:
    """
    Reproducing Kernel Hilbert Spaces (RKHS) predictor for genomic prediction.

    This model uses kernel methods to capture non-linear relationships between
    genotypes and phenotypes.

    Parameters
    ----------
    kernel : str, default='gaussian'
        The type of kernel function to use. Supported: 'gaussian' (RBF), 'linear'.
    bandwidth : float, optional
        The bandwidth parameter for the Gaussian (RBF) kernel. If None, it's
        estimated using the median heuristic on pairwise distances between
        training samples. Ignored for 'linear' kernel.
    lambda_reg : float, default=0.1
        The regularization parameter (lambda). Controls the trade-off between
        fitting the data and model complexity. Equivalent to alpha in Ridge regression.
    """
    def __init__(self, kernel='gaussian', bandwidth=None, lambda_reg=0.1):
        if kernel not in ['gaussian', 'linear']:
            raise ValueError("Unsupported kernel type. Choose 'gaussian' or 'linear'.")
        if lambda_reg <= 0:
            raise ValueError("Regularization parameter lambda_reg must be positive.")

        self.kernel = kernel
        self.bandwidth = bandwidth
        self.lambda_reg = lambda_reg
        self.alpha_ = None
        self.X_train_ = None
        self._bandwidth_estimated = None # Store the estimated bandwidth if calculated

    def _calculate_kernel_matrix(self, X1, X2=None):
        """Calculates the kernel matrix between X1 and X2."""
        if self.kernel == 'gaussian':
            # Determine bandwidth if not provided
            bw = self.bandwidth
            if bw is None:
                if self.X_train_ is None:
                     # Should not happen during predict if fit was called, but handle defensively
                     raise NotFittedError("Bandwidth needs estimation, but model not fitted yet.")
                if self._bandwidth_estimated is None:
                    # Median heuristic: median of pairwise Euclidean distances
                    distances = pairwise_distances(self.X_train_, metric='euclidean')
                    # Use non-zero distances to avoid issues if samples are identical
                    non_zero_distances = distances[distances > 0]
                    if len(non_zero_distances) > 0:
                        self._bandwidth_estimated = np.median(non_zero_distances)
                    else:
                        # Fallback if all distances are zero (e.g., all samples identical)
                        self._bandwidth_estimated = 1.0
                    print(f"Estimated Gaussian kernel bandwidth using median heuristic: {self._bandwidth_estimated:.4f}")
                bw = self._bandwidth_estimated

            # RBF kernel expects gamma = 1 / (2 * bandwidth^2)
            gamma = 1.0 / (2.0 * bw**2) if bw > 0 else 1.0
            return rbf_kernel(X1, X2, gamma=gamma)

        elif self.kernel == 'linear':
            # Linear kernel K(x, y) = x @ y.T
            if X2 is None:
                return linear_kernel(X1)
            else:
                return linear_kernel(X1, X2)
        else:
            # This case should not be reached due to __init__ check
            raise ValueError(f"Unknown kernel type: {self.kernel}")


    def fit(self, X, y):
        """
        Fit the RKHS model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training genotype data.
        y : array-like of shape (n_samples,)
            Training phenotype data.

        Returns
        -------
        self : object
            Returns the instance itself.
        """
        n_samples = X.shape[0]
        if y.shape[0] != n_samples:
            raise ValueError("Shape mismatch: X and y must have the same number of samples.")

        self.X_train_ = X

        # Calculate the training kernel matrix K_train = K(X_train, X_train)
        K_train = self._calculate_kernel_matrix(self.X_train_)

        # Solve the linear system (K_train + lambda * n * I) * alpha = y
        # Note: Some formulations use lambda*I, others lambda*n*I.
        # Using lambda*n*I makes lambda scale-invariant to n_samples.
        # Let's use lambda*I for simplicity, common in scikit-learn style implementations.
        # Adjust if results seem overly smoothed or underfit.
        identity_matrix = np.identity(n_samples)
        A = K_train + self.lambda_reg * identity_matrix

        # Solve for alpha using numpy's linear algebra solver
        try:
            self.alpha_ = np.linalg.solve(A, y)
        except np.linalg.LinAlgError:
            # Use pseudo-inverse if matrix is singular (though regularization should prevent this)
            print("Warning: Kernel matrix system may be ill-conditioned. Using pseudo-inverse.")
            A_pinv = np.linalg.pinv(A)
            self.alpha_ = A_pinv @ y

        return self

    def predict(self, X):
        """
        Predict phenotype values for new genotype data.

        Parameters
        ----------
        X : array-like of shape (n_test_samples, n_features)
            Genotype data for which to predict phenotypes.

        Returns
        -------
        y_pred : ndarray of shape (n_test_samples,)
            Predicted phenotype values.
        """
        if self.alpha_ is None or self.X_train_ is None:
            raise NotFittedError("This RKHS instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")

        # Calculate the test kernel matrix K_test = K(X_test, X_train)
        K_test = self._calculate_kernel_matrix(X, self.X_train_)

        # Predict: y_pred = K_test @ alpha
        y_pred = K_test @ self.alpha_

        return y_pred

    def get_params(self, deep=True):
        """
        Get parameters for this estimator.

        Parameters
        ----------
        deep : bool, default=True
            If True, will return the parameters for this estimator and
            contained subobjects that are estimators.

        Returns
        -------
        params : dict
            Parameter names mapped to their values.
        """
        return {"kernel": self.kernel, "bandwidth": self.bandwidth, "lambda_reg": self.lambda_reg}

    def set_params(self, **params):
        """
        Set the parameters of this estimator.

        Returns
        -------
        self : object
            Returns the instance itself.
        """
        for key, value in params.items():
            if key in self.get_params():
                setattr(self, key, value)
            else:
                raise ValueError(f"Invalid parameter {key} for estimator RKHS.")
        # Reset estimated bandwidth if relevant parameters change
        if 'bandwidth' in params or 'kernel' in params:
             self._bandwidth_estimated = None
        return self

# Example Usage (optional, for demonstration)
if __name__ == '__main__':
    # Generate sample data
    np.random.seed(42)
    n_train, n_test, n_features = 100, 50, 200
    X_train = np.random.rand(n_train, n_features) * 2 - 1
    X_test = np.random.rand(n_test, n_features) * 2 - 1

    # Simulate a non-linear relationship (e.g., interaction) + noise
    true_effects = np.random.randn(n_features)
    y_train = (X_train[:, 0] * X_train[:, 1]) * 5 + X_train @ true_effects * 0.1 + np.random.normal(0, 0.5, n_train)
    y_test = (X_test[:, 0] * X_test[:, 1]) * 5 + X_test @ true_effects * 0.1 + np.random.normal(0, 0.5, n_test)

    # --- Gaussian Kernel ---
    print("--- Testing Gaussian Kernel ---")
    rkhs_gaussian = RKHS(kernel='gaussian', lambda_reg=0.5) # Auto-bandwidth
    rkhs_gaussian.fit(X_train, y_train)
    y_pred_gaussian = rkhs_gaussian.predict(X_test)

    from sklearn.metrics import r2_score
    r2_gaussian = r2_score(y_test, y_pred_gaussian)
    print(f"Gaussian RKHS R2 Score: {r2_gaussian:.4f}")
    # Use the stored estimated bandwidth
    print(f"Used bandwidth: {rkhs_gaussian._bandwidth_estimated:.4f}")

    # --- Linear Kernel ---
    print("\n--- Testing Linear Kernel ---")
    rkhs_linear = RKHS(kernel='linear', lambda_reg=1.0)
    rkhs_linear.fit(X_train, y_train)
    y_pred_linear = rkhs_linear.predict(X_test)
    r2_linear = r2_score(y_test, y_pred_linear)
    print(f"Linear RKHS R2 Score: {r2_linear:.4f}") # Should be similar to Ridge/GBLUP
