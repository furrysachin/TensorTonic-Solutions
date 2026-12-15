import numpy as np

def stratified_split(X, y, test_size=0.3, seed=42):
    X = np.asarray(X)
    y = np.asarray(y)

    rng = np.random.default_rng(seed)

    train_indices = []
    test_indices = []

    # Visit classes in ascending order
    for label in np.unique(y):
        indices = np.where(y == label)[0]

        # Shuffle indices for this class
        rng.shuffle(indices)

        n = len(indices)
        n_test = round(n * test_size)

        # Keep at least one sample in training when possible
        if n > 1:
            n_test = min(n_test, n - 1)

        test_indices.extend(indices[:n_test])
        train_indices.extend(indices[n_test:])

    # Sort final indices
    train_indices = np.sort(train_indices)
    test_indices = np.sort(test_indices)

    return {
        "X_train": X[train_indices],
        "X_test": X[test_indices],
        "y_train": y[train_indices],
        "y_test": y[test_indices]
    }