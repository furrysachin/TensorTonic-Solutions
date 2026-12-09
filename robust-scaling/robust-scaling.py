
def robust_scaling(values):
    sorted_values = sorted(values)
    n = len(sorted_values)

    def median(arr):
        size = len(arr)
        mid = size // 2

        if size % 2 == 1:
            return arr[mid]

        return (arr[mid - 1] + arr[mid]) / 2

    q2 = median(sorted_values)

    if n % 2 == 0:
        lower = sorted_values[:n // 2]
        upper = sorted_values[n // 2:]
    else:
        lower = sorted_values[:n // 2]
        upper = sorted_values[n // 2 + 1:]

    q1 = median(lower) if lower else q2
    q3 = median(upper) if upper else q2

    iqr = q3 - q1

    if iqr == 0:
        return [x - q2 for x in values]

    return [(x - q2) / iqr for x in values]
