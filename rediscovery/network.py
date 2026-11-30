"""Empirical sparse V1 extraction, reduced from V1_redisc/load_sparse.py.

Random core and connected core selection match the two source entrypoints.
No LGN, behavioral readout, data mutation, or dependency on the source repo.
"""
import csv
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

CELL_CLASSES = ('i1Htr3a', 'e23', 'i23Pvalb', 'i23Sst', 'i23Htr3a', 'e4',
                'i4Pvalb', 'i4Sst', 'i4Htr3a', 'e5', 'i5Pvalb', 'i5Sst',
                'i5Htr3a', 'e6', 'i6Pvalb', 'i6Sst', 'i6Htr3a')
EXCITATORY_CLASSES = (1, 5, 9, 13)


def synapse_signs(network, pre):
    if 'cell_classes' not in network:
        raise ValueError(('Network snapshot predates manuscript cell classes; '
                          'regenerate the dataset.'))
    return jnp.asarray(np.where(
        np.isin(network['cell_classes'][np.asarray(pre)], EXCITATORY_CLASSES),
        1., -1.),
                       dtype=jnp.float32)


def extract_network(data_dir=None,
                    n_neurons=1000,
                    seed=42,
                    connected_selection=False,
                    paths=None):
    """Extract the same neuron subset and ordered arrays as the source loader.

    Args:
        data_dir: Optional override for the configured network directory.
        n_neurons: Number of selected neurons.
        seed: Random subset seed, matching the reference loader.
        connected_selection: Whether to select the nearest central neurons.
        paths: Optional resource dictionary returned by load_paths.

    Returns:
        Network arrays and metadata, with original source ordering preserved.
    """
    paths = paths if paths is not None else path_config.load_paths(
        data_dir=data_dir)
    with paths['network'].open('rb') as f:
        data = pickle.load(f)
    with h5py.File(paths['nodes'], 'r') as f:
        nodes = f['nodes/v1']
        x, z = np.asarray(nodes['0/x']), np.asarray(nodes['0/z'])
        empirical_ids = np.asarray(nodes['node_type_id'])
    radius = np.sqrt(x * x + z * z)
    if connected_selection:
        selected = np.sort(np.argsort(radius)[:n_neurons])
    else:
        eligible = np.flatnonzero(radius < 400)
        selected = np.sort(
            np.random.RandomState(seed).choice(eligible,
                                               n_neurons,
                                               replace=False))
    with paths['node_types'].open() as f:
        names = {
            int(row['node_type_id']): row['pop_name']
            for row in csv.DictReader(f, delimiter=' ', skipinitialspace=True)
        }
    classes = np.array([
        next(i
             for i, name in enumerate(CELL_CLASSES)
             if names[int(t)].startswith(name))
        for t in empirical_ids[selected]
    ],
                       dtype=np.int32)
    mapping = np.full(len(x), -1, dtype=np.int32)
    mapping[selected] = np.arange(n_neurons)
    types = np.zeros(n_neurons, dtype=np.int32)
    keys = ('V_th', 'g', 'E_L', 'k', 'C_m', 'V_reset', 'tau_syn', 't_ref',
            'asc_amps')
    node_params = {
        k: np.asarray([n['params'][k] for n in data['nodes']], dtype=np.float32)
        for k in keys
    }
    for i, node in enumerate(data['nodes']):
        ids = mapping[np.asarray(node['ids'])]
        types[ids[ids >= 0]] = i
    pre, post, weights, delays, receptors = [], [], [], [], []
    for edge in data['edges']:
        s, t = mapping[np.asarray(edge['source'])], mapping[np.asarray(
            edge['target'])]
        keep = (s >= 0) & (t >= 0)
        count = int(keep.sum())
        pre.append(s[keep])
        post.append(t[keep])
        weights.append(np.asarray(edge['params']['weight'])[keep])
        delays.append(np.full(count, edge['params']['delay']))
        receptors.append(np.full(count, edge['params']['receptor_type'] - 1))
    pre, post = np.concatenate(pre), np.concatenate(post)
    if not len(pre):
        raise ValueError(
            'Selected network has no recurrent synapses; use more neurons.')
    order = np.argsort(post * (max(pre.max(), post.max()) + 1) + pre)
    # Match load_sparse.load_network: only indices and weights are reordered.
    synapses = dict(indices=np.stack((post, pre), axis=1)[order],
                    weights=np.concatenate(weights)[order].astype(np.float32),
                    delays=np.concatenate(delays).astype(np.float32),
                    receptor_types=np.concatenate(receptors).astype(np.int32))
    return dict(n_neurons=n_neurons,
                node_type_ids=types,
                node_params=node_params,
                synapses=synapses,
                seed=seed,
                cell_classes=classes,
                selected_indices=selected,
                connected_selection=connected_selection)


def build_model(network):
    n = network['n_neurons']
    types = jnp.asarray(network['node_type_ids'])
    nodes = NodeParams.from_network_node_params(network['node_params'],
                                                types,
                                                dt=1.0)
    synapses = SynapsesSettings.from_network_synapses(network['synapses'],
                                                      n,
                                                      max_delay=5,
                                                      dt=1.0)
    model = BillehColumn(n_neurons=n,
                         n_neuron_types=1,
                         input_population={},
                         use_dale_law=True,
                         dt=1.0,
                         node_type_ids=types,
                         new_node_type_ids=jnp.zeros(n, dtype=jnp.int32),
                         n_new_types=1,
                         node_params=nodes,
                         synapses=synapses,
                         surrogate_grad_params=SurrogateGradientParams(
                             jnp.array([.5]), jnp.array([.3])),
                         enable_surrogate_grad=False)
    state = model.zero_state()
    params = model.init(jax.random.PRNGKey(network['seed']), state,
                        jnp.zeros(n * 4))
    cap = jnp.broadcast_to(params['params']['threshold'][0, 0],
                           synapses.init_weights.shape)
    return model, params, state, synapses, cap
