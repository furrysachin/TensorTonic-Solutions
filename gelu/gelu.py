
import numpy as np
import math

def gelu(x):
    x = np.asarray(x, dtype=float)

    erf_values = np.vectorize(math.erf)(
        x / np.sqrt(2)
    )

    return 0.5 * x * (1 + erf_values)
