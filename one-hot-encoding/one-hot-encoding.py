
import numpy as np

def one_hot(y, num_classes=None):
    y = np.asarray(y, dtype=int)

    if num_classes is None:
        num_classes = np.max(y) + 1

    N = len(y)

    result = np.zeros((N, num_classes), dtype=float)
    result[np.arange(N), y] = 1.0

    return result
