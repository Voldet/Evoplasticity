"""Empirical GLIF3, fixed LGN projection and L5e readouts from the source model.
"""
import csv
from pathlib import Path
import pickle

import h5py
import jax
import jax.numpy as jnp
import numpy as np

from rediscovery import paths as path_config
from rediscovery.models import BillehColumn
from rediscovery.models import NodeParams
from rediscovery.models import SurrogateGradientParams
from rediscovery.models import SynapsesSettings
from rediscovery.network import CELL_CLASSES
from rediscovery.network import extract_network


def load_network(data_dir=None,
                 n_neurons=9000,
                 seed=42,
                 n_types=17,
                 paths=None):
    """Load the connected source network, LGN projection, and L5 readouts.

    Args:
        data_dir: Optional override for the configured data directory.
        n_neurons: Number of selected V1 neurons.
        seed: Source network seed.
        n_types: Number of plasticity cell classes, either 2 or 17.
        paths: Optional resource dictionary returned by load_paths.

    Returns:
        The reference network and its fixed projection and readout arrays.
    """
    paths = paths if paths is not None else path_config.load_paths(
        data_dir=data_dir)
    network = extract_network(paths['data_dir'],
                              n_neurons,
                              seed,
                              connected_selection=True,
                              paths=paths)
    with h5py.File(paths['nodes']) as f:
        nodes = f['nodes/v1']
        x, z = np.asarray(nodes['0/x']), np.asarray(nodes['0/z'])
        selected = network['selected_indices']
        empirical_ids = np.asarray(nodes['node_type_id'])[selected]
    with paths['node_types'].open() as f:
        names = {
            int(row['node_type_id']): row['pop_name']
            for row in csv.DictReader(f, delimiter=' ', skipinitialspace=True)
        }
    classes = np.array([
        next(i
             for i, name in enumerate(CELL_CLASSES)
             if names[int(t)].startswith(name))
        for t in empirical_ids
    ])
    plastic_types = classes if n_types == 17 else np.where(
        np.isin(classes, [1, 5, 9, 13]), 0, 1)
    l5e = np.flatnonzero(classes == 9)
    l5e = l5e[np.argsort(x[selected][l5e])]
    if len(l5e) < 2:
        raise ValueError(
            ('Need at least two L5 excitatory neurons for readout; '
             'increase --neurons.'))
    network.update(cell_classes=classes,
                   plastic_types=plastic_types,
                   n_types=n_types,
                   group_a=l5e[:len(l5e) // 2],
                   group_b=l5e[len(l5e) // 2:])
    mapping = np.full(len(x), -1, dtype=np.int32)
    mapping[selected] = np.arange(n_neurons)
    with paths['lgn_input'].open('rb') as f:
        inputs = pickle.load(f)
    post, pre, weight = [], [], []
    for edge in inputs[0][1]:
        target = mapping[np.asarray(edge['target'])]
        keep = target >= 0
        receptor = edge['params']['receptor_type'] - 1
        post.append(target[keep] * 4 + receptor)
        pre.append(np.asarray(edge['source'])[keep])
        weight.append(np.asarray(edge['params']['weight'])[keep])
    post, pre = np.concatenate(post), np.concatenate(pre)
    order = np.argsort(post * (max(post.max(), pre.max()) + 1) + pre)
    network.update(input_target=post[order],
                   input_source=pre[order],
                   input_weights=np.concatenate(weight)[order].astype(
                       np.float32))
    return network


def build(network):
    n = network['n_neurons']
    types = jnp.asarray(network['node_type_ids'])
    nodes = NodeParams.from_network_node_params(network['node_params'], types,
                                                1.)
    synapses = SynapsesSettings.from_network_synapses(network['synapses'], n, 5,
                                                      1.)
    model = BillehColumn(
        n_neurons=n,
        n_neuron_types=network['n_types'],
        input_population={},
        use_dale_law=True,
        dt=1.,
        node_type_ids=types,
        new_node_type_ids=jnp.asarray(network['plastic_types']),
        n_new_types=network['n_types'],
        node_params=nodes,
        synapses=synapses,
        surrogate_grad_params=SurrogateGradientParams(jnp.array([.5]),
                                                      jnp.array([.3])),
        enable_surrogate_grad=False)
    state = model.zero_state()
    params = model.init(jax.random.PRNGKey(network['seed']), state,
                        jnp.zeros(4 * n))
    pre, post = np.asarray(synapses.source_indices), np.asarray(
        synapses.target_indices)
    plastic_types = jnp.asarray(network['plastic_types'])
    cap = params['params']['threshold'][plastic_types[synapses.source_indices],
                                        plastic_types[synapses.target_indices]]
    input_weights = jnp.asarray(
        network['input_weights'],
        dtype=jnp.float32) / nodes.voltage_scale[jnp.asarray(
            network['input_target'] // 4)]
    return model, params, state, synapses, cap, input_weights


def target_rates(path):
    # Original data files store spikes/ms. Keep all recorded neurons, no
    # sampling.
    with Path(path).open('rb') as f:
        rates = np.asarray(pickle.load(f), dtype=np.float32).ravel() * 1000.
    if len(rates) == 0 or not np.isfinite(rates).all() or (rates < 0).any():
        raise ValueError(f'Invalid experimental rate distribution: {path}')
    return jnp.asarray(rates)
