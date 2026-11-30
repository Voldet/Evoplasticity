"""Six minimization objectives, in manuscript order; rates are in Hz."""
import jax.numpy as jnp

OBJECTIVE_NAMES = ('L_act', '1-f_simp', '1-f_max', '1-f_async', '1-f_rate',
                   '1-f_dist')


def from_statistics(nll, spike_counts, target_counts, n_time, peak_fraction,
                    gates):
    rates = spike_counts * (1000. / n_time)
    target_rates = target_counts * (1000. / n_time)
    mean, target = jnp.mean(rates), jnp.mean(target_rates)
    maximum = jnp.max(rates)
    f_max = jnp.where(maximum <= 30., 1., 30. / jnp.maximum(maximum, 1e-30))
    denominator = jnp.maximum(mean, target)
    f_rate = jnp.where(
        denominator == 0, 1.,
        jnp.minimum(mean, target) / jnp.maximum(denominator, 1e-30))
    # Equal-sized empirical distributions: exact 1-Wasserstein, no
    # bins/quantiles.
    wasserstein = jnp.mean(jnp.abs(jnp.sort(rates) - jnp.sort(target_rates)))
    f_dist = jnp.where(target + wasserstein == 0, 1.,
                       target / jnp.maximum(target + wasserstein, 1e-30))
    return jnp.array([
        nll,
        jnp.mean(gates.astype(jnp.float32)), 1. - f_max, peak_fraction,
        1. - f_rate, 1. - f_dist
    ])


def activity_objectives(prediction, target, gates):
    """Reference interface; leading axes are validation trials/time, final is
    neurons.
    """
    prediction, target = jnp.asarray(prediction), jnp.asarray(target)
    n = prediction.shape[-1]
    p, y = prediction.reshape(-1, n), target.reshape(-1, n)
    nll = jnp.mean(p - y * jnp.log(p + 1e-10))
    return from_statistics(nll, p.sum(0), y.sum(0), p.shape[0],
                           p.mean(-1).max(), gates)
