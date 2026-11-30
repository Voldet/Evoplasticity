"""Mean-rate-preserving corruption of synthetic validation spike observations.
"""
import numpy as np


def corrupt_spikes(spikes, probability, rng):
    spikes = np.asarray(spikes, dtype=bool)
    if not 0 <= probability <= 1:
        raise ValueError('spike noise probability must be in [0,1]')
    noisy = spikes.copy()
    for neuron in range(spikes.shape[1]):
        active = np.flatnonzero(spikes[:, neuron])
        removed = active[rng.random(len(active)) < probability]
        if not len(removed):
            continue
        silent = np.flatnonzero(~spikes[:, neuron])
        if len(silent) < len(removed):
            raise ValueError(
                ('Too few originally silent bins for rate-preserving '
                 'spike replacement'))
        inserted = rng.choice(silent, len(removed), replace=False)
        noisy[removed, neuron] = False
        noisy[inserted, neuron] = True
    return noisy
