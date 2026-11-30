"""Reference eligibility traces, reward modulators, and plasticity updates."""

import dataclasses
import pickle
from typing import List, Optional, Tuple

from flax import struct
import jax
import jax.experimental
from jax.experimental import pallas as pl
import jax.experimental.sparse
import jax.numpy as jnp
import numpy as np

from rediscovery import paths as path_config


def get_target_rates_and_tau(target_rates_pth,
                             network_size,
                             dataset_name,
                             paths_config=None):
    """Load the configured target rates using the reference sampling rule.

    Args:
        target_rates_pth: Optional override for the configured data directory.
        network_size: Number of target rates to sample.
        dataset_name: The target dataset, either vcd or ibl.
        paths_config: Optional JSON file with resource paths.

    Returns:
        The sampled, sorted rates in Hz and their quantile coordinates.
    """
    paths = path_config.load_paths(paths_config, data_dir=target_rates_pth)
    rate_path = paths['vcd_rates'] if dataset_name == 'vcd' else paths[
        'ibl_rates']
    with rate_path.open('rb') as f:
        firing_data = pickle.load(f)
    firing_data = jnp.array(firing_data) * 1000.0  # Convert to Hz
    target_firing_rate = firing_data[np.random.randint(0, firing_data.size,
                                                       network_size)]
    target_firing_rate = jnp.sort(target_firing_rate)
    tau = (jnp.arange(target_firing_rate.shape[0]) +
           1.0) / target_firing_rate.shape[0]
    return target_firing_rate, tau


def huber_quantile_loss(u, tau, kappa):
    branch_1 = jnp.abs(tau - u <= 0) / (2 * kappa) * u**2
    branch_2 = jnp.abs(tau - u <= 0) * (jnp.abs(u) - 0.5 * kappa)
    return jnp.where(jnp.abs(u) <= kappa, branch_1, branch_2)


def compute_spike_rate_distribution_loss(key, spikes, target_rate):
    # TODO: not sure if this is the correct implementation
    rate = jnp.mean(spikes, axis=(0, 1))
    ind = jnp.arange(target_rate.shape[0])
    rand_ind = jax.random.permutation(key, ind)
    rate = rate[rand_ind]
    sorted_rate = jnp.sort(rate)

    u = sorted_rate - target_rate
    tau = (jnp.arange(target_rate.shape[0]) + 1.0) / target_rate.shape[0]
    loss = huber_quantile_loss(u, tau, 0.002)

    return loss


def spiking_rate_loss(key, spikes, rate_cost, target_rates):
    reg_loss = (
        compute_spike_rate_distribution_loss(key, spikes, target_rates) *
        rate_cost)
    reg_loss = jnp.mean(reg_loss)
    return reg_loss


def voltage_loss(v, voltage_offset, voltage_scale, voltage_cost):
    voltage_32 = (v - voltage_offset) / voltage_scale
    v_pos = jax.nn.relu(voltage_32 - 1.0)**2
    v_neg = jax.nn.relu(-voltage_32 + 1.0)**2
    voltage_loss = jnp.mean(jnp.sum(v_pos + v_neg, -1)) * voltage_cost
    return voltage_loss


@struct.dataclass
class RLModulator:
    """Neuromodulation for RL tasks with dense, continuous rewards.

    Simplified design matching the classification Modulator:
    - RPE: current_reward - moving_average(recent_rewards)
    - LR: Adaptive based on recent average reward

    Usage:
    >>> modulator = RLModulator.empty(window_size=20)
    >>> # After each trial step:
    >>> modulator = modulator.new_reward(reward)
    >>> rpe = modulator.rpe_signal()  # For Hebbian update
    >>> lr = modulator.learning_rate()  # For weight update
    >>> modulator = modulator.update()  # Shift history window
    """

    # Configuration
    window_size: int = struct.field(pytree_node=False)

    # State
    reward_history: jax.Array  # shape: (window_size,) - recent step rewards
    current_reward: jax.Array  # Most recent reward
    step_count: jax.Array  # Number of steps recorded (capped at window_size)

    # LR bounds
    lr_upper_bound: jax.Array
    lr_lower_bound: jax.Array

    @staticmethod
    def empty(
        window_size: int = 20,
        init_reward: float = 0.0,
        lr_upper_bound: float = 1.0,
        lr_lower_bound: float = 0.0,
    ):
        """Create an empty RLModulator with initialized parameters."""
        reward_history = jnp.full((window_size,), init_reward)
        return RLModulator(
            window_size=window_size,
            reward_history=reward_history,
            current_reward=jnp.array(init_reward),
            step_count=jnp.array(1),  # Start with 1 to avoid division by zero
            lr_upper_bound=jnp.array(lr_upper_bound),
            lr_lower_bound=jnp.array(lr_lower_bound),
        )

    def new_reward(self, reward: jax.Array):
        """Record a new step reward."""
        return dataclasses.replace(self, current_reward=reward)

    def update(self):
        """Update the reward history with the current reward (call after
        new_reward).
        """
        # Roll history and insert new reward
        reward_history = jnp.roll(self.reward_history, shift=-1)
        reward_history = reward_history.at[-1].set(self.current_reward)

        # Increment step count, capped at window_size
        step_count = jnp.minimum(self.step_count + 1, self.window_size)

        return dataclasses.replace(
            self,
            reward_history=reward_history,
            step_count=step_count,
        )

    def baseline(self) -> jax.Array:
        """Compute baseline as mean of recent rewards in the window."""
        # Only average over the valid portion of history
        return jnp.sum(self.reward_history) / self.step_count

    def rpe_signal(self) -> jax.Array:
        """Compute Reward Prediction Error: current_reward - baseline."""
        return self.current_reward - self.baseline()

    def learning_rate(self) -> jax.Array:
        """Compute learning rate based on recent performance.

        Higher baseline reward -> lower learning rate (less need to learn)
        Lower baseline reward -> higher learning rate (more adjustment needed)
        """
        # Normalize baseline to [0, 1] range
        # For RL task where reward is +1 (correct) or -1 (incorrect):
        # Map [-1, 1] -> [0, 1] for performance ratio
        performance = jnp.clip((self.baseline() + 1.0) / 2.0, 0.0, 1.0)

        # Higher performance -> lower LR
        lr_range = self.lr_upper_bound - self.lr_lower_bound
        lr = self.lr_upper_bound - performance * lr_range

        return lr


@struct.dataclass
class Modulator:
    """This class represents the neuromodulation process in the network.
    Usage:
    >>> modulator = Modulation.empty(window_size=10)
    >>> modulator.error_signal()
    Array(0.1, dtype=float32)
    >>> modulator.learning_rate()
    Array(0.5, dtype=float32)
    >>> modulator = modulator.new_reward(jnp.array(0.8)).update()
    """

    window_size: int = struct.field(pytree_node=False)
    init_reward: float
    reward_history: jax.Array  # shape: (window_size,)
    current_reward: jax.Array  # shape: (1,)
    trial_count: (
        # the number of trials in the history, thus limited by the window size
        int)
    lr_upper_bound: float
    lr_lower_bound: float

    def empty(window_size: int, init_reward: float = 0.5):
        """Create an empty Modulation object with its parameters initialized to
        zero
        """
        reward_history = jnp.zeros((window_size,))
        reward_history = reward_history.at[-1].set(init_reward)
        return Modulator(
            window_size=window_size,
            init_reward=init_reward,
            reward_history=reward_history,
            current_reward=0.0,
            lr_upper_bound=1.0,
            lr_lower_bound=0.0,
            trial_count=1,
        )

    def update(self):
        """Update the reward history with the new reward."""
        reward_history = jnp.roll(self.reward_history, shift=-1)
        reward_history = reward_history.at[-1].set(self.current_reward)
        trial_count = jnp.minimum(self.trial_count + 1, self.window_size)
        return dataclasses.replace(self,
                                   reward_history=reward_history,
                                   trial_count=trial_count)

    def new_reward(self, reward: jax.Array):
        """Update the current reward and recent rewards with a new reward."""
        return dataclasses.replace(self, current_reward=reward)

    def accuracy(self) -> jax.Array:
        """Compute the accuracy as the mean of the recent rewards."""
        avg_recent_reward = jnp.sum(self.reward_history) / self.trial_count
        return avg_recent_reward

    def rpe_signal(self) -> jax.Array:
        """Compute the reward signal as a reward prediction loss.
        The reward prediction is computed as the average of the recent rewards.
        The error signal is thus reward - average_recent_reward.
        """
        return self.current_reward - self.accuracy()

    def learning_rate(self) -> jax.Array:
        """Compute the global learning rate based on recent accuracy.
        The higher the recent accuracy, the lower the learning rate.
        """
        # linear interpolation between lower and upper bounds
        lr_range = self.lr_upper_bound - self.lr_lower_bound
        lr = self.lr_upper_bound - self.accuracy() * lr_range
        return lr


COEFF_TYPE = [
    1,
    1,
    1,
    1,
    0,
    2,
    2,
    2,
    2,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    2,
    1,
    2,
    2,
    2,
    2,
    1,
    1,
]


def get_coeff(coeff, pre_neuron_type, post_neuron_type):
    """Get the list of coefficients for the given pre and post neuron types"""
    coeff = [
        coeff[0][pre_neuron_type],
        coeff[1][post_neuron_type],
        coeff[2][pre_neuron_type],
        coeff[3][post_neuron_type],
        coeff[4],
        coeff[5][pre_neuron_type, post_neuron_type],
        coeff[6][pre_neuron_type, post_neuron_type],
        coeff[7][pre_neuron_type, post_neuron_type],
        coeff[8][pre_neuron_type, post_neuron_type],
        coeff[9][post_neuron_type],
        coeff[10][post_neuron_type],
        coeff[11][pre_neuron_type],
        coeff[12][pre_neuron_type],
        coeff[13][post_neuron_type],
        coeff[14][pre_neuron_type],
        coeff[15][post_neuron_type],
        coeff[16][pre_neuron_type],
        coeff[17][post_neuron_type],
        coeff[18][post_neuron_type],
        coeff[19][pre_neuron_type, post_neuron_type],
        coeff[20][pre_neuron_type],
        coeff[21][pre_neuron_type, post_neuron_type],
        coeff[22][pre_neuron_type, post_neuron_type],
        coeff[23][pre_neuron_type, post_neuron_type],
        coeff[24][pre_neuron_type, post_neuron_type],
        coeff[25][post_neuron_type],
        coeff[26][pre_neuron_type],
    ]
    for c in coeff:
        assert c.shape == ()
    return coeff


@struct.dataclass
class HebbianUpdate:
    n_neurons: int
    n_receptor: int
    max_delay: int
    n_neuron_types: int = struct.field(pytree_node=False)
    pre_neuron_index: jax.Array  # shape: (n_synapse,)
    post_neuron_index: jax.Array  # shape: (n_synapse,)
    pre_neuron_types: jax.Array
    post_neuron_types: jax.Array

    ## ============ three-factor rule ============
    gates: jax.Array  # shape: (27,)
    gamma: jax.Array
    et_tau: jax.Array  # shape: (n_neurons,)
    # shape: (n_neurons,) # Only depends on post neuron type
    reward_tau: jax.Array

    # ============= dataset parameters ============
    # freq: float
    # scale: float
    firing_threshold: float

    # ============= lgn2v1 parameters =============
    n_lgn2v1_params: int = struct.field(pytree_node=False)
    lgn2v1_params: jax.Array

    ## ============ two-factor rule ============
    # gates: jax.Array  # shape: (10,)
    # alpha: jax.Array  # shape: (n_neurons,)
    # beta: jax.Array  # shape: (n_neurons,)
    # gamma: jax.Array  # shape: (n_neurons,)
    # kappa: jax.Array  # shape: (n_neurons,)
    # c_plus: jax.Array  # shape: (n_neurons,)
    # c_minus: jax.Array  # shape: (n_neurons,)
    # a_plus: jax.Array  # shape: (n_synapse,)
    # a_minus: jax.Array  # shape: (n_synapse,)
    # d: jax.Array  # shape: (n_synapse,)
    # e: jax.Array  # shape: (n_synapse,)
    # et_tau: jax.Array  # shape: (n_neurons,)
    # synaptic_weight_flag: int = struct.field(default=1)
    synapse_mask: jax.Array
    weight_sign: jax.Array
    use_dale_law: bool = struct.field(pytree_node=False, default=True)
    hard_weight_threshold: bool = struct.field(pytree_node=False, default=False)
    soft_weight_threshold: bool = struct.field(pytree_node=False, default=True)
    node_type_ids: jax.Array = struct.field(pytree_node=False, default=None)
    only_ee: bool = struct.field(pytree_node=False, default=True)
    num_neuron_types: int = struct.field(pytree_node=False, default=2)
    use_dw_scaling: bool = struct.field(pytree_node=False, default=True)

    def empty(
        n_neurons: int,
        n_receptor: int,
        max_delay: int,
        n_neuron_types: int,
        n_lgn2v1_params: int,
        pre_neuron_index: jax.Array,  # shape: (n_synapse,)
        post_neuron_index: jax.Array,  # shape: (n_synapse,)
        node_type_ids: jax.Array,  # shape: (n_neurons,)
        only_ee: bool,
        use_dale_law: bool,
        weight_sign: jax.Array,  # shape: (n_synapse,)
        hard_weight_threshold: bool,
        soft_weight_threshold: bool,
    ):
        """Create an empty HebbianUpdate object with its parameters initialized
        to zero
        """
        n_synapses = len(pre_neuron_index)
        empty_gamma = []
        for coeff_type in COEFF_TYPE:
            if coeff_type == 0:
                empty_gamma.append(jnp.ones(()))
            elif coeff_type == 1:
                empty_gamma.append(jnp.ones((n_neuron_types,)))
            elif coeff_type == 2:
                empty_gamma.append(jnp.ones((n_neuron_types, n_neuron_types)))
            else:
                raise ValueError(f"Unsupported coeff_type: {coeff_type}")

        if n_neuron_types == 2:
            excitatory_ids = jnp.array([0])
        elif n_neuron_types == 4:
            excitatory_ids = jnp.array([0, 1])
        elif n_neuron_types == 9:
            excitatory_ids = jnp.array([1, 3, 5, 7])
        elif n_neuron_types == 17:
            excitatory_ids = jnp.array([1, 5, 9, 13])
        else:
            raise ValueError("Invalid number of neuron")

        pre_neuron_types = node_type_ids[pre_neuron_index]
        post_neuron_types = node_type_ids[post_neuron_index]

        synapse_mask = jnp.logical_and(
            jnp.isin(pre_neuron_types, excitatory_ids),
            jnp.isin(post_neuron_types, excitatory_ids),
        )

        assert len(empty_gamma) == 27

        return HebbianUpdate(
            n_neurons=n_neurons,
            n_receptor=n_receptor,
            max_delay=max_delay,
            n_neuron_types=n_neuron_types,
            pre_neuron_index=pre_neuron_index,
            post_neuron_index=post_neuron_index,
            pre_neuron_types=pre_neuron_types,
            post_neuron_types=post_neuron_types,
            ## ============ three-factor rule ============
            gates=jnp.zeros((27,), dtype=bool),
            gamma=empty_gamma,
            # tau are NOT used in the update rule
            et_tau=jnp.ones((n_neuron_types,)),
            reward_tau=jnp.ones((n_neuron_types,)),
            node_type_ids=node_type_ids,
            only_ee=only_ee,
            use_dale_law=use_dale_law,
            synapse_mask=synapse_mask,
            weight_sign=weight_sign,
            # freq=0.0,
            # scale=0.0,
            firing_threshold=0.0,
            n_lgn2v1_params=n_lgn2v1_params,
            lgn2v1_params=jnp.zeros(
                (n_lgn2v1_params)),  # shape: (n_lgn2v1_params,)
            hard_weight_threshold=hard_weight_threshold,
            soft_weight_threshold=soft_weight_threshold,
        )

    def decode_params_from_vector(self, encoding):
        """Decoding the decision vector from EC into the actual Hebbian update
        parameters.
        If `n_lgn2v1_params` is greater than 0, it will also decode the lgn2v1
        parameters, otherwise it is ignored.
        """
        ## ============ three-factor rule ============
        n_params = self.n_neuron_types**2
        idx = 0
        gamma = []

        for coeff_type in COEFF_TYPE:
            if coeff_type == 0:
                gamma.append(encoding[idx])
                idx += 1
            elif coeff_type == 1:
                gamma.append(encoding[idx:idx + self.n_neuron_types])
                idx += self.n_neuron_types
            elif coeff_type == 2:
                gamma.append(encoding[idx:idx + n_params].reshape(
                    self.n_neuron_types, self.n_neuron_types))
                idx += n_params
            else:
                raise ValueError(f"Unsupported coeff_type: {coeff_type}")

        firing_threshold = encoding[idx]
        idx += 1
        et_tau = encoding[idx:idx + self.n_neuron_types]
        idx += self.n_neuron_types
        reward_tau = encoding[idx:idx + self.n_neuron_types]
        idx += self.n_neuron_types
        if self.n_lgn2v1_params > 0:
            lgn2v1_params = encoding[idx:idx + self.n_lgn2v1_params]
            idx += self.n_lgn2v1_params
        else:
            lgn2v1_params = jnp.zeros((0,))

        gates = encoding[idx:idx + 27] > 0.5
        idx += 27

        gamma = [g * gate for g, gate in zip(gamma, gates)]
        assert len(gamma) == 27

        # sanity checks
        assert len(gamma) == len(self.gamma)
        assert et_tau.shape == self.et_tau.shape
        assert reward_tau.shape == self.reward_tau.shape
        assert gates.shape == self.gates.shape
        assert idx == encoding.shape[0]

        return dataclasses.replace(
            self,
            # freq=freq,
            # scale=scale,
            firing_threshold=firing_threshold,
            gamma=gamma,
            et_tau=et_tau,
            reward_tau=reward_tau,
            gates=gates,
            # lr_tau=lr_tau,
            # alpha=alpha,
            lgn2v1_params=lgn2v1_params,
        )

    def count_terms(self):
        """Count the number of terms in the update rule"""
        return jnp.sum(self.gates)

    def total_terms(self):
        return self.gates.shape[0]

    # def lr_trace_update(
    #     self,
    #     lr_trace: float,
    #     reward: float,
    #     tau: float,
    #     dt: int,
    #     alpha: float,
    # ) -> float:
    #     """
    #     alpha is a factor that controls additional contribution of the history
    #     """
    #     new_lr_trace = (lr_trace + dt * (-lr_trace / tau) +
    #                     2 * reward * (1 + alpha * lr_trace) * dt)

    #     return new_lr_trace

    # def get_lr(
    #     self,
    #     lr_trace: float,
    # ):
    #     """
    #     The range of the returned learning rate is (0, 1]
    #     """
    #     lr_trace_plus = jnp.maximum(0, lr_trace)
    #     lr = 2 / (1 + jnp.exp(lr_trace_plus))
    #     return lr

    def reward_trace_update(
        self,
        trace: float,
        reward: float,
        dt: int,
    ) -> float:
        """Model the reward decay as eligibility trace update process

        trace: the eligibility trace
        reward: the reward signal
        tau: the time constant of the reward decay
        dt: the time step
        """
        tau = self.reward_tau[self.node_type_ids]
        new_trace = trace + dt * (-trace / tau) + reward
        return new_trace

    def update_connection(
        self,
        spike_pre: jax.Array,  # shape: (n_synapse)
        spike_post: jax.Array,  # shape: (n_synapse)
        pre_e_trace: jax.Array,  # shape: (n_synapse)
        post_e_trace: jax.Array,  # shape: (n_synapse)
        reward_trace: jax.
        Array,  # shape: (n_synapse,), we use it to update weights
        pre_type: jax.Array,  # shape: (n_synapse,)
        post_type: jax.Array,  # shape: (n_synapse,)
        current_weights: jax.Array,
        threshold: jax.Array,
    ) -> float:
        """Perform three-factor based Taylor-expansion plasticity rule update
        for a single connection
        from neuron pre_index to neuron post_index
        """
        assert pre_type.dtype == post_type.dtype == jnp.int8
        gamma = get_coeff(
            self.gamma,
            pre_type,
            post_type,
        )
        reward_term = reward_trace

        ## ============ three-factor rule ============
        terms = [
            spike_pre,
            spike_post,
            pre_e_trace,
            post_e_trace,
            reward_term,
            spike_pre * spike_post,
            spike_pre * post_e_trace,
            spike_post * pre_e_trace,
            pre_e_trace * post_e_trace,
            post_e_trace * post_e_trace,
            post_e_trace * current_weights,
            pre_e_trace * current_weights,
            spike_pre * current_weights,
            spike_post * current_weights,
            spike_pre * reward_term,
            spike_post * reward_term,
            pre_e_trace * reward_term,
            post_e_trace * reward_term,
            post_e_trace * post_e_trace * current_weights,
            pre_e_trace * post_e_trace * current_weights,
            pre_e_trace * pre_e_trace * current_weights,
            spike_pre * post_e_trace * reward_term,
            spike_post * pre_e_trace * reward_term,
            pre_e_trace * post_e_trace * reward_term,
            spike_pre * spike_post * reward_term,
            post_e_trace * current_weights * reward_term,
            pre_e_trace * current_weights * reward_term,
        ]
        assert len(terms) == len(gamma)

        if self.soft_weight_threshold:
            connection_thres = threshold[pre_type, post_type]
            weight_magnitude = jnp.abs(current_weights)
            diff = connection_thres - weight_magnitude
            dw = 0
            for t, g in zip(terms, gamma):
                # ATTENTION: t might greater than 1
                dw += t * g * diff
        else:
            dw = 0
            for t, g in zip(terms, gamma):
                dw += t * g

        return dw

    def update_weights_and_traces(
        self,
        e_trace: jax.Array,  # shape: (n_neurons,)
        spike_matrix: jax.Array,
        r: float,  # r is the reward signal
        reward_trace: jax.Array,  # shape: (n_neurons,)
        lr: float,
        params,
    ) -> jax.Array:
        """Update all connections using STDP rule.
        It will call update_connection for each connection.

        Pararmeters:
        e_trace : eligibility trace of shape (n_neurons,)
        spike_matrix: spike from the lastest time step of shape (n_neurons,)
        r: reward signal
        reward_trace: reward trace of shape (n_neurons,), only depends on post
        neuron type

        Returns:
        dw: updated weights (n_synapse,)
        """
        ## ============ two-factor rule ============
        # vectorized_update = jax.vmap(
        #     self.update_connection,
        #     in_axes=(None, None, 0, 0, 0, 0, 0, 0, 0),  # m, p, z are shared
        # )
        ## ============ three-factor rule ============
        vectorized_update = jax.vmap(
            self.update_connection,
            in_axes=(0, 0, 0, 0, 0, 0, 0, 0, None),  # threshold is shared
        )
        spike_pre = spike_matrix[self.pre_neuron_index]
        spike_post = spike_matrix[self.post_neuron_index]
        pre_e_trace = e_trace[self.pre_neuron_index]
        post_e_trace = e_trace[self.post_neuron_index]
        dw = vectorized_update(
            spike_pre,
            spike_post,
            pre_e_trace,
            post_e_trace,
            reward_trace[self.post_neuron_index],
            self.pre_neuron_types,
            self.post_neuron_types,
            params["params"]["recurrent_weight_values"],
            params["params"]["threshold"],
        )

        assert dw.shape == (self.pre_neuron_index.shape[0],)

        dw = lr * dw

        reward_trace = self.reward_trace_update(
            reward_trace,
            r,
            1,
        )

        return dw, reward_trace

    def apply_updates(self,
                      params: dict,
                      dw: jax.Array,
                      dw_thres_scale: float = 0.01) -> dict:
        """Update the recurrent weights in the whole params dict"""
        current_weights = params["params"]["recurrent_weight_values"]

        # apply dw scaling
        if self.use_dw_scaling:
            dw_thres = abs(
                params["params"]["recurrent_weight_values"]) * dw_thres_scale
            dw = jax.lax.clamp(-dw_thres, dw, dw_thres)

        # only update the excitatory to excitatory connections if only_ee is
        # True,
        # otherwise update all connections
        if self.only_ee:
            dw = dw * self.synapse_mask

        new_rec_w = current_weights + dw

        # apply Dale's law if use_dale_law is True
        if self.use_dale_law:
            new_rec_w = jnp.where(self.weight_sign * new_rec_w < 0, 0,
                                  new_rec_w)

        if self.hard_weight_threshold:
            threshold = params["params"]["threshold"]
            threshold = threshold[self.pre_neuron_types, self.post_neuron_types]
            new_rec_w = jax.lax.clamp(-threshold, new_rec_w, threshold)

        dw = new_rec_w - current_weights

        params = update_in(
            params,
            ("params", ("recurrent_weight_values", ())),
            new_rec_w,
        )
        return params, dw


def update_in(original_dict, path, value):
    """Update a nested dictionary and return a new dictionary"""
    if path == ():
        return value
    else:
        key, rest = path
        return {
            **original_dict, key: update_in(original_dict[key], rest, value)
        }
