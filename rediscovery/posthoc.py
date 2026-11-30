#!/usr/bin/env python3
"""Evaluate terminal weight MSE and population PCC only AFTER rule discovery."""
import argparse
import json
from pathlib import Path
import pickle

import h5py
import numpy as np

from rediscovery.metrics import population_pcc
from rediscovery.metrics import recovered_rule
from rediscovery.metrics import weight_mse
from rediscovery.rules import decode
from rediscovery.simulation import Simulator


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--search', type=Path, required=True)
    p.add_argument('--trials', type=int, default=10)
    args = p.parse_args()
    metadata = json.loads((args.data / 'metadata.json').read_text())
    if not 1 <= args.trials <= metadata['n_trials']:
        p.error('trials must not exceed the generated dataset size')
    with (args.data / 'network.pkl').open('rb') as f:
        network = pickle.load(f)
    population = np.load(args.search / 'population.npz')
    front = population['pareto_indices']
    best = int(front[np.argmin(population['fitness'][front, 0])])
    vector = population['population'][best]
    sim = Simulator(network, metadata['rule'], metadata['train_steps'],
                    metadata.get('input_drive', 'synaptic'),
                    metadata.get('input_scale', 1.),
                    metadata.get('learning_rate', metadata.get('lr', .1)))
    physical_mse, internal_mse, pred_rates, target_rates = [], [], [], []
    with h5py.File(args.data / 'activity.h5') as activity, h5py.File(
            args.data / 'posthoc.h5') as reference:
        for i in range(args.trials):
            target = reference['clean_observations'][
                i] if 'clean_observations' in reference else activity[
                    'observations'][i]
            weights, spikes, *_ = sim.run(vector, activity['inputs'][i],
                                          activity['rewards'][i], target)
            truth = reference['final_weights'][i]
            internal_mse.append(weight_mse(weights, truth))
            physical_mse.append(
                weight_mse(weights, truth, np.asarray(sim.weight_scale)))
            pred_rates.append(
                np.asarray(spikes)[metadata['train_steps']:].mean(axis=-1))
            target_rates.append(target[metadata['train_steps']:].mean(axis=-1))
    gamma, _, _, gates = decode(vector, metadata['rule'])
    result = dict(selected_index=best,
                  trials=args.trials,
                  terminal_weight_mse=float(np.mean(physical_mse)),
                  weight_units='empirical physical units',
                  terminal_weight_mse_internal=float(np.mean(internal_mse)),
                  population_rate_pcc=population_pcc(pred_rates, target_rates),
                  recovered_rule=bool(
                      recovered_rule(metadata['rule'], np.asarray(gates),
                                     np.asarray(gamma))))
    (args.search /
     'posthoc.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
