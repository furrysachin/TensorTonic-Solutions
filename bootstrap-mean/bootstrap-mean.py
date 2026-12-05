
import numpy as np

def bootstrap_mean(x, n_bootstrap, ci, seed):
    # Convert input into NumPy array
    x = np.array(x)

    # Dataset size
    n = len(x)

    # Initialize random number generator
    rng = np.random.default_rng(seed)

    # Generate bootstrap sample indices
    indices = rng.integers(0, n, size=(n_bootstrap, n))

    # Generate bootstrap samples
    samples = x[indices]

    # Calculate mean of each bootstrap sample
    bootstrap_means = samples.mean(axis=1)

    # Calculate alpha
    alpha = (1 - ci) / 2

    # Calculate confidence interval
    lower = np.quantile(bootstrap_means, alpha)
    upper = np.quantile(bootstrap_means, 1 - alpha)

    # Return Python floats
    return {
        "bootstrap_mean": float(bootstrap_means.mean()),
        "lower": float(lower),
        "upper": float(upper)
    }
