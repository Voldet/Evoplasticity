#!/usr/bin/env python3
"""Discover Oja/STDP/R-STDP with six validation objectives and noise-aware CSO.
"""
import argparse
import json
from pathlib import Path
import pickle

import h5py
import jax
import numpy as np

from rediscovery.evolution import CSO
from rediscovery.objectives import OBJECTIVE_NAMES
from rediscovery.parallel import PopulationEvaluator
from rediscovery.rules import bounds
from rediscovery.rules import decode
from rediscovery.rules import TERM_NAMES
from rediscovery.simulation import Simulator
from rediscovery.workflow import EvolutionRun


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--candidate-batch-size', type=int)
    p.add_argument('--population', type=int, default=1000)
    p.add_argument('--generations', type=int, default=None)
    p.add_argument(
        '--eval-trials',
        type=int,
        default=1,
        help='One fresh V1 training trajectory per evaluation as in Methods')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--objective-probabilities',
                   type=float,
                   nargs=6,
                   default=[1 / 6] * 6)
    p.add_argument('--dominance-threshold', type=float, default=.7)
    p.add_argument('--re-evaluations',
                   type=int,
                   default=None,
                   help='Default N/2: 500 rediscovery, 1500 behavior')
    p.add_argument('--phi', type=float, default=0.)
    p.add_argument('--mutation-index', type=float, default=20.)
    p.add_argument('--continuous-mutation-probability', type=float)
    p.add_argument('--gate-mutation-probability', type=float)
    p.add_argument('--crowding-penalty', type=float, default=.001)
    args = p.parse_args()
    metadata = json.loads((args.data / 'metadata.json').read_text())
    if args.generations is None:
        args.generations = {
            'oja': 100,
            'stdp': 150,
            'rstdp': 150
        }[metadata['rule']]
    if args.population < 2 or args.population % 2 or args.generations < 1:
        p.error(
            'population must be positive and even; generations must be >= 1')
    if not 1 <= args.eval_trials <= metadata['n_trials']:
        p.error('eval-trials must be between 1 and the dataset trial count')
    probabilities = np.asarray(args.objective_probabilities)
    if (probabilities < 0).any(
    ) or not np.isfinite(probabilities).all() or probabilities.sum() <= 0:
        p.error(('objective probabilities must be finite, nonnegative, '
                 'and have positive sum'))
    if not .5 <= args.dominance_threshold < 1:
        p.error('dominance-threshold must be in [0.5, 1)')
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.data / 'network.pkl').open('rb') as f:
        network = pickle.load(f)
    rule = metadata['rule']
    input_drive = metadata.get('input_drive', 'synaptic')
    input_scale = metadata.get('input_scale', 1.)
    learning_rate = metadata.get('learning_rate', metadata.get('lr', .1))
    sim = Simulator(network, rule, metadata['train_steps'], input_drive,
                    input_scale, learning_rate)
    algorithm = CSO(
        *bounds(rule),
        len(TERM_NAMES[rule]),
        args.population,
        args.seed,
        probabilities / probabilities.sum(),
        threshold=args.dominance_threshold,
        n_re=args.re_evaluations,
        phi=args.phi,
        mutation_index=args.mutation_index,
        continuous_mutation_probability=args.continuous_mutation_probability,
        gate_mutation_probability=args.gate_mutation_probability,
        crowding_penalty=args.crowding_penalty)
    rng = np.random.default_rng(args.seed)
    evaluator = PopulationEvaluator(sim.evaluate_candidate, (0, 0, 0, 0),
                                    args.candidate_batch_size)
    print(f'{rule}: objectives={OBJECTIVE_NAMES}; devices={jax.devices()}',
          flush=True)

    # Only external inputs, surrogate events and target spikes are opened here.
    # posthoc.h5, true coefficients and true time constants are absent from
    # evaluation.
    with h5py.File(args.data / 'activity.h5', 'r') as data:

        def evaluate(population):
            # Independent trial samples for each fresh candidate instance.
            indices = [
                np.sort(
                    rng.choice(metadata['n_trials'],
                               args.eval_trials,
                               replace=False)) for _ in population
            ]
            batch = tuple(
                np.stack([data[name][index]
                          for index in indices])
                for name in ('inputs', 'rewards', 'observations'))
            fitness = evaluator(population, *batch)
            if fitness.shape != (len(population),
                                 6) or not np.isfinite(fitness).all():
                raise RuntimeError(f'Invalid objective values: {fitness}')
            if not ((fitness[:, 1:] >= -1e-6) &
                    (fitness[:, 1:] <= 1 + 1e-6)).all():
                raise RuntimeError(
                    'Activity/simplicity losses must be in [0,1]')
            return fitness

        evolution = EvolutionRun(algorithm, evaluate, args.seed)
        evolution.initialize()
        for generation in range(1, args.generations + 1):
            evolution.step()
            print(
                f'generation {generation}: '
                f'min={algorithm.means.min(0).round(6).tolist()}',
                flush=True)
            np.savez_compressed(args.output / 'population.npz',
                                population=algorithm.population,
                                fitness=algorithm.means,
                                m2=algorithm.m2,
                                n_eval=algorithm.counts,
                                velocity=algorithm.velocity,
                                objective_names=OBJECTIVE_NAMES,
                                generation=generation,
                                variance=algorithm.variances,
                                pareto_indices=algorithm.pareto_indices())

    front = algorithm.pareto_indices()
    best = int(front[np.argmin(algorithm.means[front, 0])])
    gamma, tau_e, tau_r, gates = decode(algorithm.population[best], rule)
    summary = dict(
        input_drive=input_drive,
        input_scale=input_scale,
        learning_rate=learning_rate,
        optimizer=algorithm.settings(),
        pareto_indices=front.tolist(),
        rule=rule,
        objective_names=OBJECTIVE_NAMES,
        generations=args.generations,
        population=args.population,
        seed=args.seed,
        eval_trials=args.eval_trials,
        objective_probabilities=(probabilities / probabilities.sum()).tolist(),
        dominance_threshold=args.dominance_threshold,
        best_activity_fitness=algorithm.means[best].tolist(),
        active_terms=[
            name for name, active in zip(TERM_NAMES[rule], np.asarray(gates))
            if active
        ],
        coefficients=np.asarray(gamma).tolist(),
        tau_E_ms=float(tau_e),
        devices=[str(d) for d in jax.devices()])
    if rule == 'rstdp':
        summary['tau_R_ms'] = float(tau_r)
    (args.output /
     'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'Saved {args.output}', flush=True)


if __name__ == '__main__':
    main()
