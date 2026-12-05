
import numpy as np

def bigram_probabilities(tokens):
    # Step 1: Create sorted vocabulary
    vocab = sorted(set(tokens))

    # Step 2: Get vocabulary size
    V = len(vocab)

    # Step 3: Create word-to-index mapping
    word_to_idx = {word: i for i, word in enumerate(vocab)}

    # Step 4: Initialize count matrix
    counts = np.zeros((V, V), dtype=int)

    # Step 5: Count adjacent word pairs
    for i in range(len(tokens) - 1):
        current_word = word_to_idx[tokens[i]]
        next_word = word_to_idx[tokens[i + 1]]

        counts[current_word, next_word] += 1

    # Step 6: Apply Add-1 smoothing
    probabilities = (counts + 1) / (counts.sum(axis=1, keepdims=True) + V)

    # Step 7: Return dictionary
    return {
        "vocab": vocab,
        "counts": counts,
        "probabilities": probabilities
    }
