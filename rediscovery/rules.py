"""The original 13/21/25-term libraries, with manuscript gate/bound decoding."""
import jax.numpy as jnp

TERM_NAMES = {
    'oja':
        ('1', 'Xpre', 'Xpost', 'W', 'Xpre*Xpost', 'Xpre*W', 'Xpost*W', 'Xpre^2',
         'Xpost^2', 'W^2', 'Xpost^2*W', 'Xpre^2*W', 'Xpre*Xpost*W'),
    'stdp': ('1', 'Spre', 'Spost', 'Xpre', 'Xpost', 'W', 'Spost*Xpre',
             'Spre*Xpost', 'Spre*Xpre', 'Spost*Xpost', 'Xpre*Xpost', 'Spre*W',
             'Spost*W', 'Xpre*W', 'Xpost*W', 'Xpre^2', 'Xpost^2', 'W^2',
             'Xpost^2*W', 'Xpre^2*W', 'Xpre*Xpost*W'),
    'rstdp': ('Spre', 'Spost', 'Xpre', 'Xpost', 'R', 'Spre*Spost', 'Spre*Xpre',
              'Spre*Xpost', 'Spre*R', 'Spost*Xpre', 'Spost*Xpost', 'Spost*R',
              'Xpre^2', 'Xpre*Xpost', 'Xpre*R', 'Xpost^2', 'Xpost*R',
              'Xpre*Spost*R', 'Spre*Xpost*R', 'Spre^2*R', 'Spost^2*R',
              'Spre*Spost*R', 'Xpre*Xpost*R', 'Spost*Xpost*R', 'Spre*Xpre*R'),
}


def bounds(rule):
    m = len(TERM_NAMES[rule])
    if rule == 'oja':
        return jnp.array([-1.] * m + [10.] +
                         [-1.] * m), jnp.array([1.] * m + [200.] + [1.] * m)
    if rule == 'stdp':
        return jnp.array([-.1] * m + [1.] +
                         [-1.] * m), jnp.array([.1] * m + [100.] + [1.] * m)
    return jnp.array([-.1] * m + [1., 50.] +
                     [0.] * m), jnp.array([.1] * m + [100., 2000.] + [1.] * m)


def decode(vector, rule):
    m = len(TERM_NAMES[rule])
    gates = vector[-m:] > (.5 if rule == 'rstdp' else 0.)
    gamma = vector[:m] * gates
    tau_e = vector[m]
    tau_r = vector[m + 1] if rule == 'rstdp' else jnp.array(200.)
    return gamma, tau_e, tau_r, gates


def terms(rule, a, b, x, y, w, r):
    one = jnp.ones_like(w)
    if rule == 'oja':
        values = (one, x, y, w, x * y, x * w, y * w, x * x, y * y, w * w,
                  y * y * w, x * x * w, x * y * w)
    elif rule == 'stdp':
        values = (one, a, b, x, y, w, b * x, a * y, a * x, b * y, x * y, a * w,
                  b * w, x * w, y * w, x * x, y * y, w * w, y * y * w,
                  x * x * w, x * y * w)
    else:
        values = (a, b, x, y, one * r, a * b, a * x, a * y, a * r, b * x, b * y,
                  b * r, x * x, x * y, x * r, y * y, y * r, x * b * r,
                  a * y * r, a * a * r, b * b * r, a * b * r, x * y * r,
                  b * y * r, a * x * r)
    return jnp.stack(values)


def constrain(weights, delta, sign, cap):
    delta = jnp.clip(delta, -.01 * jnp.abs(weights), .01 * jnp.abs(weights))
    return sign * jnp.clip(sign * (weights + delta), 0., cap)
