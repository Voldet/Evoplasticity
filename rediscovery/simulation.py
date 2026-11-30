"""Candidate-local recurrent plasticity and frozen validation, using lax.scan.
"""
import jax
import jax.numpy as jnp

from rediscovery.network import build_model
from rediscovery.network import synapse_signs
from rediscovery.objectives import from_statistics
from rediscovery.rules import constrain
from rediscovery.rules import decode
from rediscovery.rules import terms


class Simulator:

    def __init__(self,
                 network,
                 rule,
                 train_steps,
                 input_drive,
                 input_scale,
                 learning_rate=.1):
        (self.model, self.params, self.initial_state, self.synapses,
         self.cap) = build_model(network)
        if input_drive != 'synaptic' or input_scale <= 0:
            raise ValueError(('The source model requires synaptic input and a '
                              'positive input scale'))
        self.input_drive, self.input_scale = input_drive, input_scale
        self.learning_rate = learning_rate
        self.rule = rule
        self.train_steps = train_steps
        self.initial_weights = self.params['params']['recurrent_weight_values']
        self.sign = synapse_signs(network, self.synapses.source_indices)
        self.n = network['n_neurons']
        self.weight_scale = self.model.node_params.voltage_scale[
            self.synapses.target_indices]
        self.run = jax.jit(self._run)
        self.evaluate = jax.jit(self._evaluate)

    def _run(self, vector, inputs, rewards, observations):
        gamma, tau_e, tau_r, gates = decode(vector, self.rule)
        pre, post = self.synapses.source_indices, self.synapses.target_indices

        def step(carry, data):
            (state, weights, pre_trace, post_trace, reward, counts, nll,
             peak) = carry
            t, external, event, target = data
            params = {
                'params':
                    dict(self.params['params'], recurrent_weight_values=weights)
            }
            input_spikes = external.astype(jnp.float32)
            external = input_spikes * self.input_scale
            # Match all three source generators; the GLIF applies the receptor
            # filter once.
            full_input = jnp.zeros(self.n * 4).at[::4].set(external)
            state, output = self.model.apply(params, state, full_input)
            spikes = output.spikes.astype(jnp.float32)
            pre_spikes = spikes if self.rule == 'rstdp' else input_spikes
            pre_trace = (1. - 1. / tau_e) * pre_trace + pre_spikes
            post_trace = (1. - 1. / tau_e) * post_trace + spikes

            def plastic(_):
                library = terms(self.rule, pre_spikes[pre], spikes[post],
                                pre_trace[pre], post_trace[post], weights,
                                reward)
                delta = self.learning_rate * jnp.sum(gamma[:, None] * library,
                                                     axis=0)
                return constrain(weights, delta, self.sign, self.cap)

            weights = jax.lax.cond(t < self.train_steps,
                                   plastic,
                                   lambda _: weights,
                                   operand=None)
            reward = (1. - 1. / tau_r) * reward + event
            validation = t >= self.train_steps
            counts = counts + jnp.where(validation, spikes, 0.)
            loss = jnp.sum(spikes -
                           target.astype(jnp.float32) * jnp.log(spikes + 1e-10))
            nll = nll + jnp.where(validation, loss, 0.)
            peak = jnp.maximum(peak, jnp.where(validation, spikes.mean(), 0.))
            return (state, weights, pre_trace, post_trace, reward, counts, nll,
                    peak), spikes.astype(jnp.bool_)

        initial = (self.initial_state, self.initial_weights, jnp.zeros(self.n),
                   jnp.zeros(self.n), jnp.array(0.), jnp.zeros(self.n),
                   jnp.array(0.), jnp.array(0.))
        final, spikes = jax.lax.scan(
            step, initial,
            (jnp.arange(len(inputs)), inputs, rewards, observations))
        return final[1], spikes, final[5], final[6], final[7]

    def _trajectory_statistics(self, vector, inputs, rewards, observations):

        def trial(data):
            _, _, counts, nll, peak = self._run(vector, *data)
            return counts, nll, peak

        return jax.lax.map(trial, (inputs, rewards, observations))

    def evaluate_candidate(self, vector, inputs, rewards, observations):
        n_time = inputs.shape[0] * (inputs.shape[1] - self.train_steps)
        counts, losses, peaks = self._trajectory_statistics(
            vector, inputs, rewards, observations)
        target_counts = observations[:, self.train_steps:].sum(axis=(0, 1))
        return from_statistics(losses.sum() / (n_time * self.n), counts.sum(0),
                               target_counts, n_time, peaks.max(),
                               decode(vector, self.rule)[3])

    def _evaluate(self, vectors, inputs, rewards, observations):
        n_time = inputs.shape[0] * (inputs.shape[1] - self.train_steps)
        target_counts = observations[:, self.train_steps:].sum(axis=(0, 1))

        def one(vector):
            counts, losses, peaks = self._trajectory_statistics(
                vector, inputs, rewards, observations)
            gates = decode(vector, self.rule)[3]
            return from_statistics(losses.sum() / (n_time * self.n),
                                   counts.sum(0), target_counts, n_time,
                                   peaks.max(), gates)

        return jax.vmap(one)(vectors)
