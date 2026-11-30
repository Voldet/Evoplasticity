"""Source stimulus/decision protocols and Hebbian dynamics with six objectives.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from discovery.network import build
from discovery.objectives import losses
from discovery.protocols import DEFAULTS
from rediscovery.models import SparseLayer
from rediscovery.regularizer import HebbianUpdate
from rediscovery.regularizer import Modulator
from rediscovery.regularizer import RLModulator


class Net(NamedTuple):
    state: object
    weights: jax.Array


class Simulator:

    def __init__(self,
                 network,
                 visual,
                 n_train=300,
                 n_val=300,
                 n_opt=5,
                 protocol_config=None):
        self.network, self.visual = network, visual
        (self.model, self.params, self.initial_state, self.synapses, self.cap,
         self.input_weights) = build(network)
        self.initial_weights = self.params['params']['recurrent_weight_values']
        self.n, self.n_types = network['n_neurons'], network['n_types']
        self.n_train, self.n_val, self.n_opt = n_train, n_val, n_opt
        self.protocol_config = dict(DEFAULTS,
                                    optimal_step_num=n_opt,
                                    center_tolerance=60 - n_opt)
        self.protocol_config.update(protocol_config or {})
        self.input_source = jnp.asarray(network['input_source'],
                                        dtype=jnp.int32)
        self.input_target = jnp.asarray(network['input_target'],
                                        dtype=jnp.int32)
        population = dict(n_inputs=17400,
                          indices=jnp.stack(
                              (self.input_target, self.input_source), axis=1),
                          weights=jnp.asarray(network['input_weights'],
                                              dtype=jnp.float32))
        self.input_model = SparseLayer(n_neurons=self.n,
                                       n_receptors=4,
                                       input_population=population,
                                       bkg_weights=jnp.zeros(self.n * 4),
                                       enable_noise=False,
                                       node_type_ids=jnp.asarray(
                                           network['node_type_ids']),
                                       node_params=self.model.node_params,
                                       synapses=self.synapses)
        self.input_params = self.input_model.init(
            jax.random.PRNGKey(network['seed']), jnp.zeros(17400))
        self.hebbian = HebbianUpdate.empty(
            n_neurons=self.n,
            n_receptor=4,
            max_delay=self.synapses.max_delay,
            n_neuron_types=self.n_types,
            n_lgn2v1_params=0,
            pre_neuron_index=self.synapses.source_indices,
            post_neuron_index=self.synapses.target_indices,
            node_type_ids=jnp.asarray(network['plastic_types'], dtype=jnp.int8),
            only_ee=False,
            use_dale_law=True,
            weight_sign=jnp.sign(self.initial_weights),
            hard_weight_threshold=True,
            soft_weight_threshold=False)

    def _block(self, net, hebbian, events, modulator, plastic):
        reward, lr = modulator.rpe_signal(), modulator.learning_rate()

        def step(net, data):
            t, event = data
            current = self.input_model.apply(self.input_params, event)
            params = {
                'params':
                    dict(self.params['params'],
                         recurrent_weight_values=net.weights,
                         tau=hebbian.et_tau,
                         firing_threshold=hebbian.firing_threshold)
            }
            state, output = self.model.apply(params, net.state, current)
            if plastic:
                delta, trace = hebbian.update_weights_and_traces(
                    state.e_trace, output.spikes, jnp.where(t == 0, reward, 0.),
                    state.r_trace, lr, params)
                updated, _ = hebbian.apply_updates(params, delta)
                weights = updated['params']['recurrent_weight_values']
            else:
                weights, trace = net.weights, state.r_trace
            return Net(state.replace(r_trace=trace), weights), output.spikes

        return jax.lax.scan(step,
                            net, (jnp.arange(events.shape[0]), events),
                            unroll=2)

    def evaluate_protocol(self, vector, key, targets, dataset, rl=False):
        hebbian = self.hebbian.decode_params_from_vector(vector)
        modulator = RLModulator.empty(20, .6) if rl else Modulator.empty(20, .6)
        modulator = jax.tree.map(
            lambda x: jnp.asarray(x)
            if isinstance(x, (float, int)) else x, modulator)
        state = dataset.init_state(key)
        initial = (Net(self.initial_state, self.initial_weights), state,
                   modulator, jnp.zeros(self.n), jnp.array(0.), jnp.array(0.),
                   jnp.array(0.), self.initial_weights, jnp.array(0.))

        def block(carry, i, plastic):
            (net, state, modulator, counts, peak, correct, valid_count,
             snapshot, drift) = carry
            state, events = dataset.generate_input(state)
            net, spikes = self._block(net, hebbian, events, modulator, plastic)
            if rl:
                state = dataset.accumulate_spikes(state, spikes)
            action = dataset.decode_action(dataset.readout(state, spikes),
                                           hebbian.firing_threshold)
            state, outcome, score = dataset.step(state, action)
            modulator = modulator.new_reward(outcome).update()
            if not plastic:
                counts = counts + spikes.sum(0)
                peak = jnp.maximum(peak,
                                   spikes.astype(jnp.float32).mean(-1).max())
                valid = jnp.isfinite(score)
                correct = correct + jnp.where(valid, score, 0.)
                valid_count = valid_count + valid.astype(jnp.float32)
                drift = jnp.maximum(drift,
                                    jnp.max(jnp.abs(net.weights - snapshot)))
            return (net, state, modulator, counts, peak, correct, valid_count,
                    snapshot, drift), None

        trained, _ = jax.lax.scan(lambda c, i: block(c, i, True), initial,
                                  jnp.arange(self.n_train))
        (net, state, modulator, counts, peak, correct, valid_count, _,
         drift) = trained
        if rl:
            state = state.replace(
                n_trials=jnp.zeros_like(state.n_trials),
                n_success=jnp.zeros_like(state.n_success),
                cumulative_steps=jnp.zeros_like(state.cumulative_steps),
                n_total_steps=jnp.zeros_like(state.n_total_steps),
                n_correct_steps=jnp.zeros_like(state.n_correct_steps))
        validation = (net, state, modulator, counts, peak, correct, valid_count,
                      net.weights, drift)
        final, _ = jax.lax.scan(lambda c, i: block(c, i, False), validation,
                                jnp.arange(self.n_val))
        (net, state, _, counts, peak, correct, valid_count, snapshot,
         drift) = final
        if rl:
            score = dataset.get_normalized_step_efficiency(state)
            completed = state.n_trials
            duration = dataset.video_length
        else:
            score = correct / jnp.maximum(valid_count, 1.)
            completed = valid_count
            duration = dataset.pre_delay + dataset.im_slice + dataset.post_delay
        fitness = losses(score, hebbian.gates, counts, self.n_val * duration,
                         peak, targets)
        diagnostics = jnp.array([
            drift,
            jnp.max(jnp.abs(snapshot - self.initial_weights)),
            counts.sum(), completed, score, self.n_val, peak
        ])
        return fitness, diagnostics
