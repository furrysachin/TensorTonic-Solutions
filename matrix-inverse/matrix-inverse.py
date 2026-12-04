import numpy as np

def matrix_inverse(A):
    A = np.array(A, dtype=float)
    n = len(A)

    # Create augmented matrix [A | I]
    I = np.eye(n)
    aug = np.hstack((A, I))

    for i in range(n):

        # Partial pivoting: find largest absolute pivot
        pivot = i + np.argmax(np.abs(aug[i:, i]))

        # Check for singular matrix
        if abs(aug[pivot, i]) < 1e-12:
            return None

        # Swap rows
        aug[[i, pivot]] = aug[[pivot, i]]

        # Make pivot equal to 1
        aug[i] = aug[i] / aug[i, i]

        # Make other elements in column zero
        for j in range(n):
            if j != i:
                factor = aug[j, i]
                aug[j] = aug[j] - factor * aug[i]

    # Return right half
    return aug[:, n:]