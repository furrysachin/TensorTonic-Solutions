
import numpy as np

def batch_generator(X, y, batch_size, seed=None, drop_last=False):
    X = np.asarray(X)
    y = np.asarray(y)

    rng = np.random.default_rng(seed)
    
    # Generate one shuffled index array
    indices = rng.permutation(len(X))

    # Create batches using the same indices
    for start in range(0, len(X), batch_size):
        batch_indices = indices[start:start + batch_size]

        # Skip incomplete final batch if drop_last=True
        if drop_last and len(batch_indices) < batch_size:
            break

        yield (X[batch_indices], y[batch_indices])
