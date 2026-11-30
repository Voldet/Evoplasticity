"""Reference GLIF3 neuron dynamics and sparse synaptic input layers."""

from functools import partial
import os
from typing import NamedTuple, Tuple

from flax import linen as nn
from flax import struct
import jax
from jax import debug
import jax.experimental
import jax.experimental.sparse
import jax.numpy as jnp
import numpy as np

from rediscovery.regularizer import spiking_rate_loss
from rediscovery.regularizer import voltage_loss


@struct.dataclass
class SurrogateGradientParams:
    sigma: jax.Array
    amplitude: jax.Array

    def zero(self):
        return SurrogateGradientParams(sigma=jnp.zeros_like(self.sigma),
                                       amplitude=jnp.zeros_like(self.amplitude))


def gauss_pseudo(v_scaled, sigma, amplitude):
    return jnp.exp(-(v_scaled**2) / sigma**2) * amplitude


@jax.custom_gradient
def spike_gauss(v_scaled, params: SurrogateGradientParams):
    """Spike function with Gaussian surrogate gradient."""
    # normal spike function
    z = (v_scaled > 0.0).astype(jnp.float32)

    # surrogate gradient
    def grad(dy):
        de_dz = dy
        dz_dv_scaled = gauss_pseudo(v_scaled, params.sigma, params.amplitude)
        de_dv_scaled = de_dz * dz_dv_scaled

        # sigma and amplitude are not learnable
        return (
            de_dv_scaled,
            params.zero(),
        )

    return z, grad


def normalize_key_name(key):
    """Normalize the key name to lower case to suit Python's naming convention.
    """
    return {key.lower(): val for key, val in key.items()}


@struct.dataclass
class BillehColumnState:
    # (max_delay, n_neurons) buffer of z values from previous steps
    z_buf: jax.Array
    v: jax.Array
    r: jax.Array
    asc_1: jax.Array
    asc_2: jax.Array
    psc_rise: jax.Array
    psc: jax.Array
    e_trace: jax.Array  # (n_neurons,), eligibility trace
    r_trace: jax.Array  # (n_neurons,), reward trace


@struct.dataclass
class NodeParams:
    v_th: jax.Array
    g: jax.Array
    e_l: jax.Array
    k: jax.Array  # TODO: k is learnable
    decay: jax.Array
    v_reset: jax.Array
    t_ref: jax.Array
    asc_amps: jax.Array
    syn_decay: jax.Array
    psc_initial: jax.Array
    current_factor: jax.Array
    voltage_scale: jax.Array
    voltage_offset: jax.Array
    node_type_voltage_scale: jax.Array

    @classmethod
    def from_network_node_params(self, params, node_type_ids, dt):
        """Generate NodeParams from the network node parameters.
        Args:
            params (dict): from network["node_params"]
            node_type_ids (list): from network["node_type_ids"]
            dt (float): dt
        """
        node_type_ids = node_type_ids.astype(jnp.int8)
        # normalize the key name to Python's naming convention
        params = normalize_key_name(params)

        # normalize the parameters
        voltage_scale = params["v_th"] - params["e_l"]
        voltage_offset = params["e_l"]
        v_th = (params["v_th"] - voltage_offset) / voltage_scale
        e_l = (params["e_l"] - voltage_offset) / voltage_scale
        v_reset = (params["v_reset"] - voltage_offset) / voltage_scale
        asc_amps = params["asc_amps"] / voltage_scale[..., None]

        # derive the 4 parameters
        tau = params["c_m"] / params["g"]
        decay = jnp.exp(-dt / tau)
        current_factor = 1 / params["c_m"] * (1 - decay) * tau
        # TODO: reduce params["tau_syn"] to (5000, 2) by taking into account the
        # receptor type
        syn_decay = jnp.exp(-dt / params["tau_syn"])
        psc_initial = jnp.e / params["tau_syn"]

        # put in the new values
        normalized_params = {
            "v_th": v_th,
            "g": params["g"],
            "e_l": e_l,
            "k": params["k"],
            "decay": decay,
            "v_reset": v_reset,
            "t_ref": params["t_ref"],
            "asc_amps": asc_amps,
            "syn_decay": syn_decay,
            "psc_initial": psc_initial,
            "current_factor": current_factor,
            "voltage_scale": voltage_scale,
            "voltage_offset": voltage_offset,
        }

        # apply node_type_ids
        normalized_params = {
            key: val[node_type_ids] for key, val in normalized_params.items()
        }
        # convert to jax array
        normalized_params = {
            key: jnp.array(val) for key, val in normalized_params.items()
        }
        return NodeParams(node_type_voltage_scale=jnp.array(voltage_scale),
                          **normalized_params)


@struct.dataclass
class SynapsesSettings:
    n_neurons: int
    source_indices: jax.Array  # shape: (n_synapse,), source neuron index
    target_indices: jax.Array  # shape: (n_synapse,), target neuron index
    # shape: (n_synapse,), receptor type of the synapse, [0, 1, 2, 3]
    receptor_types: jax.Array
    delays: jax.Array  # shape: (n_synapse,), delay of the synapse
    init_weights: jax.Array
    max_delay: int
    flat_z_indices: jax.Array

    @classmethod
    def from_network_synapses(self, synapses, n_neurons, max_delay, dt):
        # apply the max_delay
        max_delay = min(round(max(synapses["delays"])), max_delay)
        indices = jnp.array(synapses["indices"])
        delays = jnp.round(jnp.clip(synapses["delays"], dt, max_delay) /
                           dt).astype(jnp.int32)
        # delay starts from 1, but at runtime, we need to start from 0
        delays = delays - 1
        receptor_types = jnp.array(synapses["receptor_types"])
        flat_z_indices = delays * n_neurons + indices[:, 1]

        # sanity check
        assert jnp.min(delays) >= 0
        assert jnp.max(delays) < max_delay
        assert jnp.min(receptor_types) >= 0
        assert jnp.max(receptor_types) < 4
        assert jnp.min(indices) >= 0
        assert jnp.max(indices) < n_neurons

        return SynapsesSettings(
            n_neurons=n_neurons,
            source_indices=indices[:, 1],  # see load_sparse.py:164
            target_indices=indices[:, 0],
            receptor_types=receptor_types,
            delays=delays,
            init_weights=jnp.array(synapses["weights"]),
            max_delay=max_delay,
            flat_z_indices=flat_z_indices,
        )

    def forward_with_delay(self, weights, z_buf):
        """Refactored for CUDA performance.
        Handles both single-instance and vmapped calls via Gather-Scatter.
        """
        # 1. Gather pre-synaptic activity: [n_synapses]
        # z_buf is (max_delay, n_neurons). We flatten it to use our precomputed
        # indices.
        presynaptic_activity = jnp.take(z_buf.reshape(-1), self.flat_z_indices)

        # 2. Compute weighted contributions: [n_synapses]
        synaptic_contributions = weights * presynaptic_activity

        # 3. Scatter-add to (target_neuron, receptor): [n_neurons, 4]
        # use segment_sum which is highly optimized on CUDA for shared indices.
        num_segments = self.n_neurons * 4
        segment_ids = self.target_indices * 4 + self.receptor_types

        out = jax.ops.segment_sum(synaptic_contributions, segment_ids,
                                  num_segments)

        return out.reshape(self.n_neurons, 4)


def calculate_trace(
    e_trace,
    spike,
    tau: float,
    dt: float,
):
    """Calculate neuron eligibility trace using the update rule.
    Combining the defition in
    1. "https://compneuro.neuromatch.io/tutorials/W2D3_BiologicalNeuronModels/student/W2D3_Tutorial4.html"
    Eq:300-304
    2. "Neuronal Dynamics" Eq.19.12, Eq.19.13, and Eq.19.14
    to define positive eligibility trace M and negative eligibility trace P, and
    STDP update rule, respectively.

    Input:
    e_trace: neuron eligibility trace, single variable
    spike: neuron spike, single variable
    tau: time constant
    dt: time interval
    neruon_flag: pre or post

    Output:
    new_trace: updated neuron eligibility trace

    Notes:
    Garantuee that the eligibility trace P/M is always positive for pre-synaptic
    neuron
    and always negative for post-synaptic neuron.
    """
    decay_term = -dt * e_trace / tau
    spike_term = spike
    new_trace = e_trace + decay_term + spike_term
    return new_trace


class BillehColumnOutput(NamedTuple):
    """Model output for the FullModule model."""

    spikes: jax.Array  # (n_neurons,)
    voltage: jax.Array  # (n_neurons,)


class BillehColumn(nn.Module):
    # static means these fields will influence data flow in the model
    n_neurons: int = struct.field(pytree_node=False)
    n_neuron_types: int = struct.field(pytree_node=False)
    input_population: dict = struct.field(pytree_node=False)
    use_dale_law: bool = struct.field(pytree_node=False)
    dt: float
    node_type_ids: jax.Array
    new_node_type_ids: jax.Array
    n_new_types: int
    node_params: NodeParams
    synapses: SynapsesSettings
    surrogate_grad_params: SurrogateGradientParams
    # enable surrogate gradient support, required by gradient-based optimizers
    enable_surrogate_grad: bool = struct.field(pytree_node=False, default=False)

    def setup(self):
        init_weights = (self.synapses.init_weights /
                        self.node_params.node_type_voltage_scale[
                            self.node_type_ids[self.synapses.target_indices]]
                       )  # normailization of weights

        self.recurrent_weight_values = self.param(
            "recurrent_weight_values",
            nn.initializers.constant(init_weights, dtype=jnp.float32),
            init_weights.shape,
        )

        def inv_sigmoid(x):
            return jnp.log(x / (1 - x))

        self.k = self.param(
            "k",
            nn.initializers.constant(inv_sigmoid(self.node_params.k),
                                     dtype=jnp.float32),
            self.node_params.k.shape,
        )
        self.tau = self.param("tau", nn.initializers.ones,
                              (self.n_neuron_types,))
        # The firing threshold used for binary classification
        self.firing_threshold = self.param(
            "firing_threshold", nn.initializers.constant(0.1,
                                                         dtype=jnp.float32), ())

        source_new_types = self.new_node_type_ids[
            self.synapses.source_indices].astype(jnp.int32)
        target_new_types = self.new_node_type_ids[
            self.synapses.target_indices].astype(jnp.int32)

        n_new_types = self.n_new_types
        # thres[i, j] is the threshold for synapses from pre type i to post type
        # j
        pair_indices = source_new_types * n_new_types + target_new_types

        # Calculate thres and -thres weights for each type pair
        # no need to separate positive and negative weights here
        # because we also have dale law constraint, which handles the sign issue
        threshold = jax.ops.segment_max(jnp.abs(init_weights),
                                        pair_indices,
                                        num_segments=n_new_types * n_new_types)
        threshold = threshold.reshape((n_new_types, n_new_types))

        self.threshold = self.param(
            "threshold",
            nn.initializers.constant(threshold, dtype=jnp.float32),
            threshold.shape,
        )

    def zero_state(self) -> BillehColumnState:
        n_neurons = self.n_neurons
        n_receptors = 4
        # calculate the max delay
        if self.enable_surrogate_grad:
            # surrogate gradient works on floating point numbers
            z0_buf = jnp.zeros((self.synapses.max_delay, n_neurons),
                               dtype=float)
        else:
            z0_buf = jnp.zeros((self.synapses.max_delay, n_neurons), dtype=bool)
        v0 = jnp.ones((n_neurons,)) * (self.node_params.v_th * 0.0 +
                                       1.0 * self.node_params.v_reset)
        r0 = jnp.zeros((n_neurons,))
        asc_10 = jnp.zeros((n_neurons,))
        asc_20 = jnp.zeros((n_neurons,))
        psc_rise0 = jnp.zeros((n_neurons, n_receptors))
        psc0 = jnp.zeros((n_neurons, n_receptors))
        """
        post-synaptic: post-synaptic eligibility trace M, relate to LTD & A_minus
        pre-synaptic: pre-synaptic eligibility trace P, relate to LTP & A_plus

        Note that during the update period, M is always negative and P is always positive.
        """
        e_trace = jnp.zeros((n_neurons,))
        r_trace = jnp.zeros((n_neurons,))

        return BillehColumnState(
            z_buf=z0_buf,
            v=v0,
            r=r0,
            asc_1=asc_10,
            asc_2=asc_20,
            psc_rise=psc_rise0,
            psc=psc0,
            e_trace=e_trace,
            r_trace=r_trace,
        )

    def batch_zero_state(self, batch_size: int) -> BillehColumnState:
        init_state = self.zero_state()
        init_state = jax.tree.map(
            lambda x: jnp.broadcast_to(x, (batch_size, *x.shape)), init_state)
        return init_state

    def __call__(
        self,
        state: BillehColumnState,
        x: jax.Array,
    ) -> Tuple[BillehColumnState, BillehColumnOutput]:
        """Compute a single step of the BillehColumn with a single input x. No
        batch dim.
        """
        # previous z is the first element of z_buf
        prev_z = state.z_buf[0]

        i_rec = self.synapses.forward_with_delay(self.recurrent_weight_values,
                                                 state.z_buf)

        # TODO: is this correct?
        # currently, the inputs are connected to the first receptor of each
        # neuron
        # rec_inputs = i_rec.at[:, 0].add(x)
        x_reshaped = x.reshape(4, self.n_neurons).T
        assert x_reshaped.shape == i_rec.shape == (self.n_neurons, 4)
        rec_inputs = i_rec + x_reshaped

        # Update post-synaptic current (PSC)
        new_psc_rise = (self.node_params.syn_decay * state.psc_rise +
                        rec_inputs * self.node_params.psc_initial
                       )  # shape: (n_neurons,)
        # Post synaptic current
        new_psc = (state.psc * self.node_params.syn_decay +
                   self.dt * self.node_params.syn_decay * state.psc_rise
                  )  # shape: (n_neurons,)

        # Compute new refractory state
        new_r = jax.nn.relu(state.r + prev_z * self.node_params.t_ref - self.dt)

        # Compute new adaptive synaptic currents
        asc_amps = self.node_params.asc_amps
        k = jax.nn.sigmoid(self.k)
        new_asc_1 = jnp.exp(
            -self.dt * k[:, 0]) * state.asc_1 + prev_z * asc_amps[:, 0]
        new_asc_2 = jnp.exp(
            -self.dt * k[:, 1]) * state.asc_2 + prev_z * asc_amps[:, 1]

        # Compute reset current and input current
        reset_current = prev_z * (self.node_params.v_reset -
                                  self.node_params.v_th)
        input_current = jnp.sum(state.psc,
                                axis=-1)  # sum over different receptors

        # Compute decayed voltage
        decayed_v = self.node_params.decay * state.v

        # Compute total current
        gathered_g = self.node_params.g * self.node_params.e_l
        c1 = input_current + state.asc_1 + state.asc_2 + gathered_g

        # Compute new voltage
        new_v = decayed_v + self.node_params.current_factor * c1 + reset_current

        # Compute voltage scaling factor
        normalizer = self.node_params.v_th - self.node_params.e_l
        v_sc = (new_v - self.node_params.v_th) / normalizer

        if self.enable_surrogate_grad:
            new_z = spike_gauss(v_sc, self.surrogate_grad_params)
            new_z = jnp.where(new_r > 0.0, jnp.zeros_like(new_z), new_z)
            assert new_z.dtype == jnp.float32
        else:
            new_z = v_sc > 0
            new_z = jnp.where(new_r > 0.0, jnp.zeros_like(new_z), new_z)
            assert new_z.dtype == bool

        # eligibility trace
        new_e_trace = jax.vmap(partial(calculate_trace, dt=self.dt))(
            state.e_trace, new_z, self.tau[self.new_node_type_ids])

        # Update z_buf
        new_z_buf = jnp.roll(state.z_buf, 1, axis=0).at[0].set(new_z)

        outputs = BillehColumnOutput(
            new_z,
            new_v * self.node_params.voltage_scale +
            self.node_params.voltage_offset,
        )

        new_state = BillehColumnState(
            new_z_buf,
            new_v,
            new_r,
            new_asc_1,
            new_asc_2,
            new_psc_rise,
            new_psc,
            new_e_trace,
            state.r_trace,
        )

        return new_state, outputs

    def spikes_loss(self, spikes, rate_cost, target_rate):
        key = self.make_rng()
        return spiking_rate_loss(key, spikes, rate_cost, target_rate)

    def voltage_loss(self, voltage, voltage_cost):
        return voltage_loss(
            voltage,
            self.node_params.voltage_offset,
            self.node_params.voltage_scale,
            voltage_cost,
        )


class SparseLayer(nn.Module):
    """SparseLayer is used to map inputs from the LGN to the receptors."""

    n_neurons: int = struct.field(pytree_node=False)
    n_receptors: int = struct.field(pytree_node=False)
    input_population: dict
    bkg_weights: dict
    enable_noise: bool = struct.field(pytree_node=False)
    node_type_ids: jax.Array
    node_params: NodeParams
    synapses: SynapsesSettings

    def setup(self):
        input_weights = self.input_population["weights"].astype(jnp.float32)
        input_indices = self.input_population["indices"]
        # the index is a combination of receptor and neuron index
        input_weights = (
            input_weights / self.node_params.node_type_voltage_scale[
                self.node_type_ids[input_indices[:, 0] // self.n_receptors]])

        # TODO: What does this mean "models.py:447 this actutually is not used;
        # we used the decoded noise"?
        bkg_weights = self.bkg_weights / jnp.repeat(
            self.node_params.node_type_voltage_scale[self.node_type_ids],
            self.n_receptors,
        )
        self.norm_bkg_weights = bkg_weights * 10.0

        self.input_dense_shape = (
            self.n_receptors * self.n_neurons,
            self.input_population["n_inputs"],
        )
        sparse_w_in = jax.experimental.sparse.BCOO(
            (input_weights, input_indices), shape=self.input_dense_shape)
        self.input_weight_values = self.param(
            "input_weight_values",
            nn.initializers.constant(sparse_w_in.data, dtype=jnp.float32),
            sparse_w_in.data.shape,
        )
        # STATIC MAPPING: Store these as constants to avoid BCOO overhead
        self.target_segment_ids = input_indices[:, 0]  # Where it goes in (N*4)
        self.source_lgn_indices = input_indices[:,
                                                1]  # Where it comes from in LGN

    def __call__(self, inp: jax.Array) -> jax.Array:
        # 1. Gather: Pick values from LGN input
        gathered_inp = jnp.take(inp, self.source_lgn_indices)

        # 2. Multiply: Weight the gathered inputs
        weighted_inp = self.input_weight_values * gathered_inp

        # 3. Scatter: Accumulate into (neuron * receptor) segments
        num_segments = self.n_neurons * self.n_receptors
        input_current = jax.ops.segment_sum(weighted_inp,
                                            self.target_segment_ids,
                                            num_segments)

        if self.enable_noise:
            key = self.make_rng()
            rest_of_brain = jnp.sum(jax.random.uniform(key, (10,)) < 0.1, -1)
            noise_input = self.norm_bkg_weights * rest_of_brain / 10.0
            input_current = input_current + noise_input

        return input_current


class OutputLayer(nn.Module):
    """OutputLayer is used to map the output of the neurons to the desired
    output size.
    """

    seq_len: int = struct.field(pytree_node=False)
    down_sample: bool = struct.field(pytree_node=False)
    output_mode: str = struct.field(pytree_node=False)
    n_output: int = struct.field(pytree_node=False, init=False)

    def setup(self):
        super().__init__()
        if self.output_mode == "garrett":
            self.n_output = 2
        elif self.output_mode == "vcd_grating":
            self.n_output = 2
        elif self.output_mode == "ori_diff":
            self.n_output = 2
        elif self.output_mode == "evidence":
            self.n_output = 2
        elif self.output_mode == "10class":
            self.n_output = 10
        else:
            raise ValueError(f"Unrecognized output_mode: {self.output_mode}")
        self.output_head = nn.Dense(self.n_output)

    def __call__(self, spikes: jax.Array) -> jax.Array:
        # TODO lRout_pop
        out_pop_spikes = spikes

        output = self.output_head(out_pop_spikes)

        mean_output = output.reshape((int(self.seq_len / self.down_sample),
                                      self.down_sample, self.n_output))
        mean_output = jnp.mean(mean_output, 1)

        return mean_output
