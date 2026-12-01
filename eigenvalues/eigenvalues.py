
import numpy as np

def calculate_eigenvalues(matrix):
    matrix = np.array(matrix, dtype=float)

    eigenvalues = np.linalg.eigvals(matrix)

    return np.sort(eigenvalues).astype(float)
