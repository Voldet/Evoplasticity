"""Source task sessions, independently keyed per candidate and evaluation."""
from functools import partial

import numpy as np

from discovery.protocols import make_task
from rediscovery.parallel import PopulationEvaluator


class BehavioralEvaluator:

    def __init__(self,
                 sim,
                 visual,
                 tasks,
                 targets,
                 natural_path,
                 seed,
                 batch_size=None):
        self.sim, self.tasks, self.targets = sim, tasks, targets
        self.rng = np.random.default_rng(seed)
        self.datasets = {
            name:
                make_task(name, sim.network, visual, targets, natural_path,
                          sim.protocol_config) for name in tasks
        }
        self.evaluators = {
            name:
                PopulationEvaluator(
                    partial(sim.evaluate_protocol,
                            dataset=dataset,
                            rl=name == 'ibl'), (0, 0, None), batch_size)
            for name, dataset in self.datasets.items()
        }
        self.last_diagnostics = None

    def evaluate_with_keys(self, population, keys):
        fitness, diagnostics = [], []
        for name in self.tasks:
            fit, diag = self.evaluators[name](population, keys, self.targets)
            fitness.append(fit)
            diagnostics.append(diag)
        values = np.mean(fitness, axis=0)
        self.last_diagnostics = np.asarray(diagnostics)
        if values.shape != (len(population),
                            6) or not np.isfinite(values).all():
            raise RuntimeError(
                'Expected six finite behavioral objective losses')
        if ((values < -1e-6) | (values > 1 + 1e-6)).any():
            raise RuntimeError(
                'All behavioral objective losses must be in [0,1]')
        if not np.all(self.last_diagnostics[:, :, 0] == 0.):
            raise RuntimeError('Validation changed recurrent weights')
        return values

    def __call__(self, population):
        # Each source dataset owns its stimulus RNG and protocol state.
        keys = np.stack(
            (np.zeros(len(population), dtype=np.uint32),
             self.rng.integers(2**31, size=len(population), dtype=np.uint32)),
            axis=1)
        return self.evaluate_with_keys(population, keys)
