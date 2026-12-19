import numpy as np

def relu(x):
    """
    Implement ReLU activation function.
    """
    def apply(value):
        if isinstance(value, list):
            return [apply(item) for item in value]
        if value > 0:
            return float(value)
        return 0.0

    return np.array(apply(x))
