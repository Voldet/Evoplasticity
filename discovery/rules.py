"""27-term behavioral library copied in order from V1_new_search_space.

The source uses a mixture of scalar, pre-type, post-type and full-pair
coefficients, with one shared binary gate per term.
"""
import jax.numpy as jnp
import numpy as np

TERM_NAMES = ('Spre', 'Spost', 'Xpre', 'Xpost', 'R', 'Spre*Spost', 'Spre*Xpost',
              'Spost*Xpre', 'Xpre*Xpost', 'Xpost^2', 'Xpost*W', 'Xpre*W',
              'Spre*W', 'Spost*W', 'Spre*R', 'Spost*R', 'Xpre*R', 'Xpost*R',
              'Xpost^2*W', 'Xpre*Xpost*W', 'Xpre^2*W', 'Spre*Xpost*R',
              'Spost*Xpre*R', 'Xpre*Xpost*R', 'Spre*Spost*R', 'Xpost*W*R',
              'Xpre*W*R')

COEFFICIENT_KINDS = ('pre', 'post', 'pre', 'post', 'scalar', 'pair', 'pair',
                     'pair', 'pair', 'post', 'post', 'pre', 'pre', 'post',
                     'pre', 'post', 'pre', 'post', 'post', 'pair', 'pre',
                     'pair', 'pair', 'pair', 'pair', 'post', 'pre')


def coefficient_size(n_types):
    return sum(1 if kind == 'scalar' else n_types *
               n_types if kind == 'pair' else n_types
               for kind in COEFFICIENT_KINDS)


def bounds(n_types=17):
    c = coefficient_size(n_types)
    # jax_training.py defaults: neuron/synapse bounds=1, seq_len=150,
    # readout threshold in [0.01,100].
    return (np.array([-1.] * c + [.01] + [1.] * (2 * n_types) + [0.] * 27,
                     dtype=np.float32),
            np.array([1.] * c + [100.] + [150.] * (2 * n_types) + [1.] * 27,
                     dtype=np.float32))


def decode(vector, n_types, pre_types, post_types):
    c = coefficient_size(n_types)
    if vector.shape[-1] != c + 1 + 2 * n_types + len(TERM_NAMES):
        raise ValueError(
            'Genome must encode one coefficient per term and synapse type')
    gates = vector[-27:] > .5
    coefficients = []
    offset = 0
    for kind in COEFFICIENT_KINDS:
        size = (1 if kind == 'scalar' else n_types *
                n_types if kind == 'pair' else n_types)
        value = vector[offset:offset + size]
        shape = (n_types, n_types) if kind == 'pair' else (
            n_types,
            1) if kind == 'pre' else (1, n_types) if kind == 'post' else ()
        coefficients.append(
            jnp.broadcast_to(value.reshape(shape), (n_types, n_types)))
        offset += size
    coefficients = jnp.stack(coefficients) * gates[:, None, None]
    return (coefficients, vector[c], vector[c + 1:c + 1 + n_types],
            vector[c + 1 + n_types:c + 1 + 2 * n_types], gates)


def weight_change(coefficients,
                  a,
                  b,
                  x,
                  y,
                  w,
                  r,
                  pre_types=None,
                  post_types=None):
    terms = (a, b, x, y, r, a * b, a * y, b * x, x * y, y * y, y * w, x * w,
             a * w, b * w, a * r, b * r, x * r, y * r, y * y * w, x * y * w,
             x * x * w, a * y * r, b * x * r, x * y * r, a * b * r, y * w * r,
             x * w * r)
    delta = jnp.zeros_like(w)
    for coefficient, term in zip(coefficients, terms):
        if pre_types is not None:
            coefficient = coefficient[pre_types, post_types]
        delta = delta + coefficient * term
    return delta
