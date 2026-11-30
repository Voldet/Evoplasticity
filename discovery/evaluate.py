#!/usr/bin/env python3
"""Run the manuscript's independent 500-trial final test AFTER convergence.

Example: python -m discovery.evaluate --search results/vcd
No evolutionary update or test-to-search feedback occurs in this command.
"""
import argparse
import json
from pathlib import Path
import pickle

import numpy as np

from discovery.evaluation import BehavioralEvaluator
from discovery.network import target_rates
from discovery.objectives import OBJECTIVE_NAMES
from discovery.simulation import Simulator
from discovery.stimuli import VisualInput
from rediscovery import paths as path_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--search', type=Path, required=True)
    path_config.add_arguments(p, visual=True)
    p.add_argument('--test-trials', type=int, default=500)
    p.add_argument('--training-trials', type=int, default=300)
    p.add_argument('--sessions', type=int, default=1)
    p.add_argument('--seed', type=int, default=0x54455354)
    p.add_argument('--candidate-batch-size', type=int)
    args = p.parse_args()
    if min(args.test_trials, args.training_trials, args.sessions) < 1:
        p.error('Trial/session counts must be positive')
    summary = json.loads((args.search / 'summary.json').read_text())
    config = summary['config']
    pop = np.load(args.search / 'population.npz')
    front = pop['pareto_indices']
    best = int(front[np.argmin(pop['fitness'][front, 0])])
    with (args.search / 'network.pkl').open('rb') as f:
        network = pickle.load(f)
    if args.paths_config is None:
        args.paths_config = args.search / config.get('paths_config',
                                                     path_config.DEFAULT_CONFIG)
        for name in path_config.PATH_OVERRIDES:
            if getattr(args, name) is None and config.get(name) is not None:
                setattr(args, name, args.search / config[name])
    paths = path_config.load_paths(
        args.paths_config, args.data_dir,
        **{name: getattr(args, name) for name in path_config.PATH_OVERRIDES[1:]})
    csv_path = paths['lgn_csv']
    cache = paths['lgn_cache'] if args.lgn_cache else path_config.lgn_cache_dir(
        csv_path, paths['lgn_cache'])
    visual = VisualInput(csv_path, cache)
    sim = Simulator(network, visual, args.training_trials, args.test_trials,
                    config['optimal_actions'], summary.get('protocol_config'))
    rate_path = paths['ibl_rates'] if config['task'] == 'ibl' else paths[
        'vcd_rates']
    targets = target_rates(rate_path)
    natural = paths['natural_images']
    evaluate = BehavioralEvaluator(sim, visual, summary['sessions'], targets,
                                   natural, args.seed,
                                   args.candidate_batch_size)
    fitness, diagnostics = [], []
    for _ in range(args.sessions):
        fitness.append(evaluate(pop['population'][best:best + 1])[0])
        diagnostics.append(evaluate.last_diagnostics[:, 0].tolist())
    losses = np.mean(fitness, axis=0)
    result = dict(selected_index=best,
                  test_trials_or_action_step_budget=args.test_trials,
                  training_trials_or_action_steps=args.training_trials,
                  sessions=args.sessions,
                  seed=args.seed,
                  objective_names=OBJECTIVE_NAMES,
                  losses=losses.tolist(),
                  scores=(1 - losses).tolist(),
                  frozen_test_diagnostics=diagnostics)
    (args.search /
     'final_test.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
