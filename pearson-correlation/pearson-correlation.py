
import numpy as np

def pearson_correlation(X):

    X = np.array(X, dtype=float)

    # Calculate mean
    mean = np.mean(X, axis=0)

    # Center the data
    X_centered = X - mean

    # Sample covariance matrix
    cov = (X_centered.T @ X_centered) / (X.shape[0] - 1)

    # Standard deviation
    std = np.sqrt(np.diag(cov))

    # Outer product
    denominator = np.outer(std, std)

    # Initialize with NaN
    corr = np.full(cov.shape, np.nan)

    # Calculate correlation
    np.divide(cov, denominator, out=corr,
              where=denominator != 0)

    return corr
