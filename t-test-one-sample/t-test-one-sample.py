
import numpy as np

def t_test_one_sample(x, mu0):
    x = np.array(x, dtype=float)

    mean = np.mean(x)
    s = np.std(x, ddof=1)

    if s == 0:
        if mean == mu0:
            return 0.0
        return float('inf') if mean > mu0 else float('-inf')

    t = (mean - mu0) / (s / np.sqrt(len(x)))

    return float(t)
