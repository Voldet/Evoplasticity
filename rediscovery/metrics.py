"""Post-search metrics from Methods; never called by candidate fitness."""
import numpy as np


def weight_mse(predicted, reference, scale=1.):
    difference = (np.asarray(predicted, dtype=np.float64) -
                  np.asarray(reference, dtype=np.float64)) * scale
    return float(np.mean(difference * difference))


def population_pcc(predicted, reference):
    a, b = np.asarray(predicted, dtype=np.float64).ravel(), np.asarray(
        reference, dtype=np.float64).ravel()
    a, b = a - a.mean(), b - b.mean()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return None if denominator == 0 else float(np.dot(a, b) / denominator)


def recovered_rule(rule, gates, coefficients):
    positive, negative = {
        'oja': (4, 10),
        'stdp': (6, 7),
        'rstdp': (17, 18)
    }[rule]
    return (set(np.flatnonzero(gates)) == {positive, negative} and
            float(coefficients[positive]) > 0 and
            float(coefficients[negative]) < 0)


def biological_scores(fitness):
    """Mean of four scores, each min-max normalized across the FINAL population.
    """
    scores = 1. - np.asarray(fitness)[:, 2:6]
    span = np.ptp(scores, axis=0)
    normalized = (scores - scores.min(axis=0)) / np.where(span == 0, 1., span)
    return normalized.mean(axis=1)
