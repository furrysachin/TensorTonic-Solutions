
import numpy as np

def matrix_normalization(matrix, axis, norm_type):

    matrix = np.array(matrix, dtype=float)

    if norm_type == "l1":
        norm = np.sum(np.abs(matrix), axis=axis, keepdims=True)

    elif norm_type == "l2":
        norm = np.sqrt(np.sum(matrix ** 2, axis=axis, keepdims=True))

    elif norm_type == "max":
        norm = np.max(np.abs(matrix), axis=axis, keepdims=True)

    else:
        raise ValueError("Invalid norm type")

    # Handle zero norm
    norm = np.where(norm == 0, 1, norm)

    return matrix / norm
