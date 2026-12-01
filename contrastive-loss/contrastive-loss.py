
import numpy as np

def contrastive_loss(a, b, y, margin=1.0, reduction="mean"):

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    y = np.asarray(y, dtype=float)

    # Calculate Euclidean distance for each pair
    distances = np.linalg.norm(a - b, axis=-1)

    # Similar pair loss
    similar_loss = y * (distances ** 2)

    # Dissimilar pair loss
    dissimilar_loss = (1 - y) * (np.maximum(0, margin - distances) ** 2)

    # Total loss
    losses = similar_loss + dissimilar_loss

    if reduction == "mean":
        return float(np.mean(losses))

    elif reduction == "sum":
        return float(np.sum(losses))
