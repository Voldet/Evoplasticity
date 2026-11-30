#!/usr/bin/env python3
"""Generate fresh synthetic ground truth; the search never reads rule
parameters.
"""
import argparse
import json
from pathlib import Path
import pickle

import h5py
import jax
import numpy as np

from rediscovery import paths as path_config
from rediscovery.network import extract_network
from rediscovery.noise import corrupt_spikes
from rediscovery.rules import TERM_NAMES
from rediscovery.simulation import Simulator


def ground_truth(rule):
    m = len(TERM_NAMES[rule])
    tau = [100.] if rule == 'oja' else [20., 500.] if rule == 'rstdp' else [20.]
    vector = np.zeros(2 * m + len(tau), dtype=np.float32)
    positive, negative = {
        'oja': (4, 10),
        'stdp': (6, 7),
        'rstdp': (17, 18)
    }[rule]
    vector[positive] = 1. if rule == 'oja' else .01
    vector[negative] = -vector[positive]
    vector[m:m + len(tau)] = tau
    vector[-m + positive] = vector[-m + negative] = 1.
    return vector


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rule', choices=TERM_NAMES, required=True)
    p.add_argument('--output', type=Path, required=True)
    path_config.add_arguments(p)
    p.add_argument('--neurons', type=int, default=1000)
    p.add_argument('--trials', type=int, default=10000)
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--train-steps', type=int, default=1000)
    p.add_argument('--learning-rate', type=float, default=.1)
    p.add_argument(
        '--input-drive',
        choices=['synaptic'],
        default='synaptic',
        help='Source generator event layout with GLIF receptor filtering')
    p.add_argument(
        '--input-scale',
        type=float,
        default=1.,
        help='Reference-generator input gain in normalized current units')
    p.add_argument('--spike-noise',
                   type=float,
                   choices=[0., .05, .20, .50],
                   default=0.)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if not 0 < args.train_steps < args.steps or args.trials < 1:
        p.error('Require 0 < train-steps < steps and trials >= 1')
    if not np.isfinite(
            args.input_scale) or args.input_scale <= 0 or not np.isfinite(
                args.learning_rate) or args.learning_rate <= 0:
        p.error('input-scale and learning-rate must be finite and positive')
    if args.output.exists():
        p.error('Output directory already exists')
    paths = path_config.load_paths(args.paths_config, args.data_dir)
    network = extract_network(paths['data_dir'],
                              args.neurons,
                              args.seed,
                              paths=paths)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / 'network.pkl').open('wb') as f:
        pickle.dump(network, f)
    metadata = dict(
        rule=args.rule,
        n_neurons=args.neurons,
        n_trials=args.trials,
        steps=args.steps,
        train_steps=args.train_steps,
        dt_ms=1.,
        seed=args.seed,
        spike_noise=args.spike_noise,
        input_drive=args.input_drive,
        input_scale=args.input_scale,
        learning_rate=args.learning_rate,
        input_mapping_source=(
            'Reference generators: unit Poisson spikes passed '
            'through fixed alpha synapses'),
        protocol=('Each independent trial: plastic training prefix, '
                  'frozen validation suffix.'))
    (args.output /
     'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    sim = Simulator(network, args.rule, args.train_steps, args.input_drive,
                    args.input_scale, args.learning_rate)
    rng = np.random.default_rng(args.seed)
    noise_rng = np.random.default_rng(
        np.random.SeedSequence([args.seed, 0x4e4f4953]))
    low, high = (50., 100.) if args.rule == 'oja' else (100., 200.)
    with h5py.File(args.output / 'activity.h5',
                   'w') as f, h5py.File(args.output / 'posthoc.h5',
                                        'w') as posthoc:
        shape = (args.trials, args.steps, args.neurons)
        inputs = f.create_dataset('inputs',
                                  shape,
                                  dtype='bool',
                                  compression='lzf',
                                  chunks=(1, args.steps, args.neurons))
        observed = f.create_dataset('observations',
                                    shape,
                                    dtype='bool',
                                    compression='lzf',
                                    chunks=(1, args.steps, args.neurons))
        rewards = f.create_dataset('rewards', (args.trials, args.steps),
                                   dtype='int8')
        clean = posthoc.create_dataset(
            'clean_observations',
            shape,
            dtype='bool',
            compression='lzf',
            chunks=(1, args.steps, args.neurons)) if args.spike_noise else None
        final_weights = posthoc.create_dataset(
            'final_weights', (args.trials, len(sim.initial_weights)),
            dtype='float32')
        for i in range(args.trials):
            rates = rng.uniform(low, high, args.neurons)
            external = rng.random(
                (args.steps, args.neurons)) < -np.expm1(-rates / 1000.)
            reward = np.zeros(args.steps, dtype=np.float32)
            if args.rule == 'rstdp':
                reward = np.where(
                    rng.random(args.steps) < 1 / 150.,
                    rng.choice([-1., 1.], args.steps), 0.).astype(np.float32)
            weights, spikes, _, _, _ = sim.run(ground_truth(args.rule),
                                               external, reward,
                                               np.zeros_like(external))
            clean_spikes = np.asarray(spikes)
            target_spikes = clean_spikes.copy()
            if args.spike_noise:
                target_spikes[args.train_steps:] = corrupt_spikes(
                    clean_spikes[args.train_steps:], args.spike_noise,
                    noise_rng)
                clean[i] = clean_spikes
            inputs[i], observed[i], rewards[i] = external, target_spikes, reward
            final_weights[i] = np.asarray(weights)
            if i == 0 or (i + 1) % 100 == 0 or i + 1 == args.trials:
                print(
                    f'{args.rule}: trial {i+1}/{args.trials}; '
                    f'validation mean='
                    f'{np.asarray(spikes)[args.train_steps:].mean()*1000:.4f} Hz',
                    flush=True)
    print(f'Saved {args.output}; devices={jax.devices()}', flush=True)


if __name__ == '__main__':
    main()
