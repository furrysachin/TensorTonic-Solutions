import numpy as np

def pca_projection(X, k):
    X = np.array(X, dtype=float)

    # 1. Center the data
    X_centered = X - np.mean(X, axis=0)

    # 2. Compute covariance matrix
    cov = (X_centered.T @ X_centered) / (len(X) - 1)

    # 3. Calculate eigenvalues and eigenvectors
    eigenvalues, eigenvectors = np.linalg.eigh(cov)

    # 4. Sort eigenvectors by descending eigenvalues
    idx = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, idx[:k]]

    # 5. Project data onto top-k components
    projected = X_centered @ eigenvectors

    return projected.tolist()