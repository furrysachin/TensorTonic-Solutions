
import math

def poisson_pmf_cdf(lam, k):
    prob = math.exp(-lam)

    pmf = 0.0
    cdf = 0.0

    for i in range(k + 1):
        if i == k:
            pmf = prob

        cdf += prob
        prob = prob * lam / (i + 1)

    return {
        "pmf": float(pmf),
        "cdf": float(cdf)
    }
