
import numpy as np

def covariance_matrix(X):

    # Convert input into NumPy array
    X = np.array(X, dtype=float)

    # Number of samples
    N = X.shape[0]

    # Calculate mean of each feature
    mean = np.mean(X, axis=0)

    # Center the data
    X_centered = X - mean

    # Calculate covariance matrix
    cov = (X_centered.T @ X_centered) / (N - 1)

    return cov
