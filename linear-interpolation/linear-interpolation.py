
def linear_interpolation(values):
    result = values.copy()
    n = len(result)

    i = 0

    while i < n:
        if result[i] is not None:
            i += 1
            continue

        # Find the next known value
        left = i - 1
        right = i

        while result[right] is None:
            right += 1

        left_value = result[left]
        right_value = result[right]

        # Calculate the gap between values
        step = (right_value - left_value) / (right - left)

        # Fill missing values
        for j in range(left + 1, right):
            result[j] = left_value + step * (j - left)

        i = right + 1

    return result
