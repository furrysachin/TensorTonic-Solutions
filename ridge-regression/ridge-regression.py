import numpy as np

def ridge_regression(X, y, lam):
    X = np.array(X, dtype=float)
    y = np.array(y, dtype=float)

    d = X.shape[1]
    I = np.eye(d)

    A = X.T @ X + lam * I
    b = X.T @ y

    w = np.linalg.solve(A, b)

    return w.tolist()