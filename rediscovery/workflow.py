"""EvoX ask/evaluate/tell lifecycle for the manuscript CSO and JAX simulations.
"""
from evox import Algorithm
from evox import Problem
from evox import State
from evox.core.module import use_state
from evox.core.workflow import Workflow
import jax
import numpy as np


class _CSOAlgorithm(Algorithm):

    def __init__(self, core):
        self.core = core

    def _snapshot(self):
        c = self.core
        return dict(population=c.population,
                    fitness=c.means,
                    m2=c.m2,
                    n_eval=c.counts,
                    velocity=c.velocity,
                    variance=c.variances)

    def setup(self, key):
        return State(**self._snapshot())

    def init_ask(self, state):
        return self.core.population, state

    def init_tell(self, state, fitness):
        self.core.observe(np.asarray(fitness))
        return state.update(**self._snapshot())

    def ask(self, state):
        offspring, velocity = self.core.offspring()
        indices = self.core.reevaluation_indices()
        state = state.update(offspring=offspring,
                             offspring_velocity=velocity,
                             re_eval_idx=indices)
        return np.concatenate((self.core.population[indices], offspring)), state

    def tell(self, state, fitness):
        fitness = np.asarray(fitness)
        indices = np.asarray(state.re_eval_idx)
        self.core.observe(fitness[:len(indices)], indices)
        self.core.survive(np.asarray(state.offspring),
                          np.asarray(state.offspring_velocity),
                          fitness[len(indices):])
        return state.update(**self._snapshot())


class _FitnessProblem(Problem):

    def __init__(self, evaluate):
        self.evaluate_population = evaluate

    def setup(self, key):
        return State()

    def evaluate(self, state, population):
        return self.evaluate_population(np.asarray(population)), state


class _HostWorkflow(Workflow):
    """EvoX lifecycle without whole-step JIT around host I/O/selection.

    The installed EvoX 0.9 StdWorkflow has an uninitialized _shmap_step when
    jit_step=False. Use its public Workflow/use_state API instead of modifying
    the environment or tracing Python/NumPy statistics through JAX.
    """

    def __init__(self, algorithm, problem):
        self.algorithm, self.problem = algorithm, problem

    def setup(self, key):
        return State(first_step=True, generation=0)

    def step(self, state):
        initial = state.first_step
        ask = self.algorithm.init_ask if initial else self.algorithm.ask
        tell = self.algorithm.init_tell if initial else self.algorithm.tell
        population, state = use_state(ask)(state)
        fitness, state = use_state(self.problem.evaluate)(state, population)
        state = use_state(tell)(state, fitness)
        return state.update(first_step=False, generation=state.generation + 1)


class EvolutionRun:

    def __init__(self, core, evaluate, seed):
        # Simulation is already JIT/vmap compiled and distributed in
        # PopulationEvaluator.
        # Keep population statistics/selection on the host without tracing
        # Python I/O.
        self.workflow = _HostWorkflow(_CSOAlgorithm(core),
                                      _FitnessProblem(evaluate))
        self.state = self.workflow.init(jax.random.PRNGKey(seed))

    def initialize(self):
        self.state = self.workflow.step(self.state)

    def step(self):
        self.state = self.workflow.step(self.state)
