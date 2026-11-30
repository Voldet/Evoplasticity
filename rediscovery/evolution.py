"""Noise-aware multi-objective CSO, reduced from V1_redisc/ec_algorithm.py.

CPU selection keeps orchestration simple; the expensive simulations run in JAX.
The least-evaluated parents are re-evaluated each generation. Welford
statistics and velocities survive selection. Simplicity has exactly zero
variance.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import expit


def dominance(means, variance, counts, threshold=.7):
    # Methods: evaluation-level sample variance, not variance of the mean.
    # Counts refine the online estimates but must not rescale the comparison.
    spread = np.sqrt(variance[:, None, :] + variance[None, :, :])
    difference = means[None, :, :] - means[:, None, :]
    probability = expit(difference / (spread + 1e-12))
    # Only simplicity is deterministic. A zero observed variance on a
    # stochastic objective still uses the manuscript's logistic/epsilon rule.
    simplicity = difference[..., 1]
    probability[..., 1] = np.where(simplicity > 0, 1.,
                                   np.where(simplicity < 0, 0., .5))
    result = (probability.transpose(1, 0, 2)
              <= threshold).all(-1) & (probability > threshold).any(-1)
    np.fill_diagonal(result, False)
    return result


def fronts(relation):
    """Rank cycles together, preserving all dominance edges between components.

    Probabilistic dominance need not be transitive. Collapsing strongly
    connected components produces a DAG; its source components form each
    front. For an acyclic relation this is ordinary non-dominated sorting.
    """
    graph = csr_matrix(relation)
    n_components, labels = connected_components(graph,
                                                directed=True,
                                                connection='strong')
    source, target = graph.nonzero()
    cross = labels[source] != labels[target]
    components = csr_matrix((np.ones(np.count_nonzero(cross), dtype=bool),
                             (labels[source[cross]], labels[target[cross]])),
                            shape=(n_components, n_components))
    incoming = np.asarray(components.sum(axis=0)).ravel()
    remaining = np.ones(n_components, dtype=bool)
    while remaining.any():
        current = remaining & (incoming == 0)
        yield np.flatnonzero(current[labels])
        remaining[current] = False
        incoming -= np.asarray(components[current].sum(axis=0)).ravel()


def select(means, variance, counts, size, threshold=.7, penalty=.001):
    relation = dominance(means, variance, counts, threshold)
    selected = []
    for front in fronts(relation):
        if len(selected) + len(front) <= size:
            selected.extend(front.tolist())
        else:
            values = means[front]
            distance = np.zeros(len(front))
            for k in range(means.shape[1]):
                order = np.argsort(values[:, k], kind='stable')
                span = np.ptp(values[:, k])
                if span > 0:
                    distance[order[[0, -1]]] = np.inf
                    distance[order[1:-1]] += (values[order[2:], k] -
                                              values[order[:-2], k]) / span
            stochastic = [0, 2, 3, 4, 5]
            normalized = variance[:, stochastic] / (
                variance[:, stochastic].max(axis=0) + 1e-12)
            adjusted = distance - penalty * normalized[front].mean(axis=1)
            selected.extend(front[np.argsort(
                -adjusted, kind='stable')[:size - len(selected)]].tolist())
        if len(selected) == size:
            break
    return np.asarray(selected)


def evaluation_variance(m2, counts):
    """Unbiased variance; c=1 borrows the mean over Q_n candidates with c>=2."""
    reliable = counts >= 2
    if not np.any(reliable):
        raise ValueError(
            'Re-evaluate at least one parent before survivor selection')
    variance = m2 / np.maximum(counts[:, None] - 1, 1)
    variance[~reliable] = variance[reliable].mean(axis=0)
    variance[:, 1] = 0.
    return variance


class CSO:

    def __init__(self,
                 lower,
                 upper,
                 n_gate,
                 pop_size=100,
                 seed=42,
                 probabilities=None,
                 phi=0.,
                 threshold=.7,
                 n_re=None,
                 mutation_index=20.,
                 continuous_mutation_probability=None,
                 gate_mutation_probability=None,
                 crowding_penalty=.001):
        self.lower, self.upper = np.asarray(lower), np.asarray(upper)
        self.n_gate, self.size = n_gate, pop_size
        if pop_size < 2 or pop_size % 2:
            raise ValueError('Population size must be positive and even')
        # V1_redisc and V1_new_search_space call NSGACSOPoly with phi=0.
        # EvoX Polynomial uses pro_m/d; both repositories pass int(.02*d)
        # for values and int(.05*M) for gates (NOT probabilities .02/.05).
        # Keep these actual numeric settings; sec supplies the operator forms.
        self.n_re = pop_size // 2 if n_re is None else n_re
        self.mutation_index = mutation_index
        self.p_c = (int((len(lower) - n_gate) * .02) /
                    (len(lower) - n_gate) if continuous_mutation_probability
                    is None else continuous_mutation_probability)
        self.p_g = (int(n_gate * .05) / n_gate if gate_mutation_probability
                    is None else gate_mutation_probability)
        self.crowding_penalty = crowding_penalty
        if not (1 <= self.n_re <= pop_size and phi >= 0 and mutation_index > 0
                and 0 <= self.p_c <= 1 and 0 <= self.p_g <= 1 and
                .5 <= threshold < 1 and crowding_penalty >= 0):
            raise ValueError('Invalid evolutionary hyperparameter')
        self.rng = np.random.default_rng(seed)
        self.phi, self.threshold = phi, threshold
        self.probabilities = np.ones(
            6) / 6 if probabilities is None else np.asarray(probabilities)
        if self.probabilities.shape != (6,) or not np.isfinite(
                self.probabilities).all() or (
                    self.probabilities
                    < 0).any() or self.probabilities.sum() <= 0:
            raise ValueError(
                'Six finite nonnegative objective probabilities are required')
        self.probabilities = self.probabilities / self.probabilities.sum()
        self.population = self.rng.uniform(
            self.lower, self.upper, (pop_size, len(lower))).astype(np.float32)
        self.velocity = np.zeros_like(self.population)
        self.means = np.zeros((pop_size, 6))
        self.m2 = np.zeros_like(self.means)
        self.variances = np.zeros_like(self.means)
        self.counts = np.zeros(pop_size)

    def reevaluation_indices(self, n_re=None):
        """Supplementary Algorithm 1: smallest counts, random tie breaking."""
        n_re = self.n_re if n_re is None else n_re
        if not 1 <= n_re <= self.size:
            raise ValueError('n_re must be between 1 and population size')
        return np.lexsort((self.rng.random(self.size), self.counts))[:n_re]

    def observe(self, values, indices=None):
        indices = np.arange(
            self.size) if indices is None else np.asarray(indices)
        values = np.asarray(values)
        if values.shape != (len(indices), 6) or len(
                np.unique(indices)) != len(indices):
            raise ValueError(
                ('One six-objective observation per distinct candidate '
                 'is required'))
        self.counts[indices] += 1
        delta = values - self.means[indices]
        self.means[indices] += delta / self.counts[indices, None]
        self.m2[indices] += delta * (values - self.means[indices])
        self.m2[:, 1] = 0.

    def offspring(self):
        positions, velocity = self.population.copy(), self.velocity.copy()
        pairs = self.rng.permutation(self.size).reshape(-1, 2)
        objectives = self.rng.choice(6, size=len(pairs), p=self.probabilities)
        left, right = self.means[pairs[:, 0],
                                 objectives], self.means[pairs[:, 1],
                                                         objectives]
        choose_left = (left < right) | ((left == right) &
                                        (self.rng.random(len(pairs)) < .5))
        winners = np.where(choose_left, pairs[:, 0], pairs[:, 1])
        losers = np.where(choose_left, pairs[:, 1], pairs[:, 0])
        l1, l2, l3 = self.rng.random((3, len(pairs), positions.shape[1]))
        center = self.population.mean(axis=0)
        velocity[losers] = (
            l1 * self.velocity[losers] + l2 *
            (self.population[winners] - self.population[losers]) +
            self.phi * l3 * (center - self.population[losers]))
        positions[losers] += velocity[losers]
        # The reference implementations use polynomial mutation for both
        # value parameters and latent gates, including signed Oja/STDP gates.
        d = positions.shape[1] - self.n_gate
        eta = self.mutation_index + 1.

        def mutate(values, lower, upper, probability):
            x = np.clip((values - lower) / (upper - lower), 0., 1.)
            u = self.rng.random(x.shape)
            change = np.where(
                u <= .5, (2 * u + (1 - 2 * u) * (1 - x)**eta)**(1 / eta) - 1,
                1 - (2 * (1 - u) + 2 * (u - .5) * x**eta)**(1 / eta))
            mask = self.rng.random(x.shape) < probability
            return values + mask * change * (upper - lower)

        positions[:, :d] = mutate(positions[:, :d], self.lower[:d],
                                  self.upper[:d], self.p_c)
        positions[:, d:] = mutate(positions[:, d:], self.lower[d:],
                                  self.upper[d:], self.p_g)
        return np.clip(positions, self.lower,
                       self.upper).astype(np.float32), velocity

    def survive(self, offspring, velocity, values):
        means = np.concatenate((self.means, values))
        m2 = np.concatenate((self.m2, np.zeros_like(values)))
        counts = np.concatenate((self.counts, np.ones(self.size)))
        variance = evaluation_variance(m2, counts)
        keep = select(means, variance, counts, self.size, self.threshold,
                      self.crowding_penalty)
        self.population = np.concatenate((self.population, offspring))[keep]
        self.velocity = np.concatenate((self.velocity, velocity))[keep]
        self.means, self.m2, self.counts = means[keep], m2[keep], counts[keep]
        self.variances = variance[keep]

    def pareto_indices(self):
        relation = dominance(self.means, self.variances, self.counts,
                             self.threshold)
        return next(fronts(relation))

    def settings(self):
        return dict(
            population=self.size,
            re_evaluations=self.n_re,
            phi=self.phi,
            mutation_index=self.mutation_index,
            continuous_mutation_probability=self.p_c,
            gate_mutation_probability=self.p_g,
            dominance_threshold=self.threshold,
            crowding_penalty=self.crowding_penalty,
            objective_probabilities=self.probabilities.tolist(),
            gate_mutation_operator='polynomial',
            parameter_source=dict(
                phi='NSGACSOPoly call: phi=0',
                mutation_index='EvoX Polynomial default dis_m=20',
                continuous_mutation_probability='int(0.02*d_cont)/d_cont',
                gate_mutation_probability='int(0.05*M)/M',
                dominance_threshold='1-alpha, source alpha=0.3',
                crowding_penalty='non_dominate_with_confidence: k=0.001'))
