"""Manuscript behavioral scores, always returned as six minimization losses."""
import jax.numpy as jnp

OBJECTIVE_NAMES = ('1-f_task', '1-f_simp', '1-f_max', '1-f_async', '1-f_rate',
                   '1-f_dist')


def wasserstein_1d(a, b):
    """Exact W1 for empirical samples, including unequal sample sizes, in Hz."""
    a, b = jnp.sort(a), jnp.sort(b)
    support = jnp.sort(jnp.concatenate((a, b)))
    cdf_a = jnp.searchsorted(a, support[:-1], side='right') / a.size
    cdf_b = jnp.searchsorted(b, support[:-1], side='right') / b.size
    return jnp.sum(jnp.abs(cdf_a - cdf_b) * jnp.diff(support))


def losses(task_score, gates, spike_counts, n_time, peak_fraction,
           target_rates):
    rates = spike_counts * (1000. / n_time)
    mean, target_mean = rates.mean(), target_rates.mean()
    maximum = rates.max()
    f_max = jnp.where(maximum <= 30., 1., 30. / jnp.maximum(maximum, 1e-30))
    denominator = jnp.maximum(mean, target_mean)
    f_rate = jnp.where(
        denominator == 0., 1.,
        jnp.minimum(mean, target_mean) / jnp.maximum(denominator, 1e-30))
    distance = wasserstein_1d(rates, target_rates)
    f_dist = jnp.where(target_mean + distance == 0., 1.,
                       target_mean / jnp.maximum(target_mean + distance, 1e-30))
    return jnp.array([
        1 - task_score,
        gates.astype(jnp.float32).mean(), 1 - f_max, peak_fraction, 1 - f_rate,
        1 - f_dist
    ])
