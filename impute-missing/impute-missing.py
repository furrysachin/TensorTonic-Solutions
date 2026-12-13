
import numpy as np

def impute_missing(X, strategy="mean"):
    arr = np.array(X, dtype=float, copy=True)

    is_1d = arr.ndim == 1

    if is_1d:
        arr = arr.reshape(-1, 1)

    for j in range(arr.shape[1]):
        col = arr[:, j]
        valid = col[~np.isnan(col)]

        if len(valid) == 0:
            fill = 0.0
        elif strategy == "mean":
            fill = np.mean(valid)
        elif strategy == "median":
            fill = np.median(valid)
        else:
            raise ValueError("Invalid strategy")

        col[np.isnan(col)] = fill

    return arr.ravel() if is_1d else arr
