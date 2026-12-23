
import numpy as np

def adamw_step(w, m, v, grad, lr, beta1, beta2, weight_decay, eps):
    w = np.asarray(w, dtype=float)
    m = np.asarray(m, dtype=float)
    v = np.asarray(v, dtype=float)
    grad = np.asarray(grad, dtype=float)

    # Update first moment
    new_m = beta1 * m + (1 - beta1) * grad

    # Update second moment
    new_v = beta2 * v + (1 - beta2) * (grad ** 2)

    # Adam adaptive update
    adaptive_update = lr * new_m / (np.sqrt(new_v) + eps)

    # Decoupled weight decay
    decay = lr * weight_decay * w

    # Update weights
    new_w = w - adaptive_update - decay

    return {
        "new_w": np.asarray(new_w),
        "new_m": np.asarray(new_m),
        "new_v": np.asarray(new_v)
    }
