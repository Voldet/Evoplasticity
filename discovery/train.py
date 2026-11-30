#!/usr/bin/env python3
"""Behavioral rule discovery: joint VCD or IBL, with six manuscript objectives.
"""
import argparse
import json
import os
from pathlib import Path
import pickle

import jax
import numpy as np

from discovery.evaluation import BehavioralEvaluator
from discovery.network import load_network
from discovery.network import target_rates
from discovery.objectives import OBJECTIVE_NAMES
from discovery.rules import bounds
from discovery.rules import TERM_NAMES
from discovery.simulation import Simulator
from discovery.stimuli import VisualInput
from rediscovery import paths as path_config
from rediscovery.evolution import CSO
from rediscovery.metrics import biological_scores
from rediscovery.workflow import EvolutionRun


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',
                   choices=['vcd', 'grating', 'naturalimage', 'ibl'],
                   default='vcd')
    path_config.add_arguments(p, visual=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--neurons', type=int, default=9000)
    p.add_argument(
        '--types',
        type=int,
        choices=[4, 289],
        default=289,
        help='Ordered synapse type pairs: 4 (2x2) or 289 (17x17 cell classes).')
    p.add_argument('--network-seed', type=int, default=42)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--train-steps',
                   type=int,
                   default=300,
                   help='VCD trials or IBL action-step budget')
    p.add_argument('--validation-steps', type=int, default=300)
    p.add_argument('--optimal-actions', type=int, default=5)
    p.add_argument(
        '--candidate-batch-size',
        type=int,
        help=
        'Optional per-device memory limit; default batches the full population')
    p.add_argument('--population', type=int, default=3000)
    p.add_argument('--generations', type=int, default=300)
    p.add_argument('--re-evaluations',
                   type=int,
                   default=None,
                   help='Default N/2: 500 rediscovery, 1500 behavior')
    p.add_argument('--phi', type=float, default=0.)
    p.add_argument('--mutation-index', type=float, default=20.)
    p.add_argument('--continuous-mutation-probability', type=float)
    p.add_argument('--gate-mutation-probability', type=float)
    p.add_argument('--crowding-penalty', type=float, default=.001)
    p.add_argument('--objective-probabilities',
                   type=float,
                   nargs=6,
                   default=[1 / 6] * 6)
    p.add_argument('--dominance-threshold', type=float, default=.7)
    args = p.parse_args()
    n_cell_types = {4: 2, 289: 17}[args.types]
    if args.population < 2 or args.population % 2 or min(
            args.train_steps, args.validation_steps, args.generations) < 1:
        p.error(('Require even population >=2 and positive '
                 'train/validation steps and generations.'))
    if not 1 <= args.optimal_actions <= 18:
        p.error('optimal-actions must fit in the 18 available movement steps.')
    paths = path_config.load_paths(
        args.paths_config, args.data_dir,
        **{name: getattr(args, name) for name in path_config.PATH_OVERRIDES[1:]})
    natural, csv_path = paths['natural_images'], paths['lgn_csv']
    cache = paths['lgn_cache'] if args.lgn_cache else path_config.lgn_cache_dir(
        csv_path, paths['lgn_cache'])
    args.output.mkdir(parents=True, exist_ok=False)
    print(
        f'task={args.task}, devices={jax.devices()}, '
        f'objectives={OBJECTIVE_NAMES}',
        flush=True)
    network = load_network(paths['data_dir'],
                           args.neurons,
                           args.network_seed,
                           n_cell_types,
                           paths=paths)
    print(
        f'V1: {args.neurons} neurons, '
        f'{len(network["synapses"]["weights"])} recurrent synapses; '
        f'readout groups {len(network["group_a"])}/{len(network["group_b"])}',
        flush=True)
    visual = VisualInput(csv_path, cache)
    sim = Simulator(network, visual, args.train_steps, args.validation_steps,
                    args.optimal_actions)
    target = target_rates(paths['ibl_rates'] if args.task ==
                          'ibl' else paths['vcd_rates'])
    tasks = ['grating', 'naturalimage'] if args.task == 'vcd' else [args.task]
    algorithm = CSO(
        *bounds(n_cell_types),
        27,
        args.population,
        args.seed,
        probabilities=args.objective_probabilities,
        threshold=args.dominance_threshold,
        n_re=args.re_evaluations,
        phi=args.phi,
        mutation_index=args.mutation_index,
        continuous_mutation_probability=args.continuous_mutation_probability,
        gate_mutation_probability=args.gate_mutation_probability,
        crowding_penalty=args.crowding_penalty)
    evaluate = BehavioralEvaluator(sim, visual, tasks, target, natural,
                                   args.seed, args.candidate_batch_size)
    evolution = EvolutionRun(algorithm, evaluate, args.seed)
    evolution.initialize()
    for generation in range(1, args.generations + 1):
        evolution.step()
        print(
            f'generation {generation}: '
            f'min losses={algorithm.means.min(0).round(6).tolist()}',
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
                            pareto_indices=algorithm.pareto_indices(),
                            biological_scores=biological_scores(
                                algorithm.means))
    config = {
        key:
            os.path.relpath(value, args.output)
            if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config['paths_config'] = os.path.relpath(paths['config_file'], args.output)
    summary = dict(
        lgn_input_mapping=(
            '1.3*(1-exp(-rate_Hz/1000)); source SparseLayer layout '
            'and GLIF receptor filtering'),
        protocol_config=sim.protocol_config,
        optimizer=algorithm.settings(),
        pareto_indices=algorithm.pareto_indices().tolist(),
        config=config,
        objective_names=OBJECTIVE_NAMES,
        term_names=TERM_NAMES,
        devices=[str(d) for d in jax.devices()],
        sessions=tasks,
        target_mean_rate_Hz=float(target.mean()),
        diagnostic_names=[
            'max_validation_weight_change', 'max_training_weight_change',
            'validation_spike_count', 'completed_validation_trials',
            'task_score', 'validation_action_steps_or_trials', 'peak_fraction'
        ],
        last_evaluation_diagnostics=evaluate.last_diagnostics.tolist())
    (args.output /
     'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    with (args.output / 'network.pkl').open('wb') as f:
        pickle.dump(network, f)
    print(f'Saved {args.output}', flush=True)


if __name__ == '__main__':
    main()
