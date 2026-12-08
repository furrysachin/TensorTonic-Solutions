def target_encoding(categories, targets):
    sums = {}
    counts = {}

    # Calculate sum and count for each category
    for category, target in zip(categories, targets):
        sums[category] = sums.get(category, 0) + target
        counts[category] = counts.get(category, 0) + 1

    # Replace each category with its mean target
    result = []

    for category in categories:
        mean = sums[category] / counts[category]
        result.append(float(mean))

    return result