import numpy as np

def zscore_standardize(X, axis=0, eps=1e-8):
    X = np.array(X, dtype=float)

    mean = np.mean(X, axis=axis, keepdims=True)
    std = np.std(X, axis=axis, keepdims=True)

    std = np.where(std <= eps, 1.0, std)

    return (X - mean) / std