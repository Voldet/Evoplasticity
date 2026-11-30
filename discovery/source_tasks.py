"""Source task protocols. Analysis and unused source losses are omitted; the six
objectives live in discovery.objectives.
"""
from abc import ABC
from abc import abstractmethod
from collections import OrderedDict
import dataclasses
from functools import partial
from typing import Any, Optional, Tuple

from evox import dataclass
from evox import pytree_field
from evox.core.distributed import POP_AXIS_NAME
import jax
import jax.numpy as jnp
import numpy as np

from discovery import lgn as lgn_model
from rediscovery.regularizer import Modulator
from rediscovery.regularizer import RLModulator


@dataclass
class AbstractTaskState(ABC):
    pass


@dataclass
class VCDGratingTaskState(AbstractTaskState):
    key: jax.Array
    prev_orientation: float
    prev_img_key: jax.Array
    change_flag: bool
    labels: jax.Array
    weights: jax.Array
    lgn_buffer: jax.Array
    trial_valid: bool = True


@dataclass
class VCDNITaskState(AbstractTaskState):
    key: jax.Array
    prev_index: int
    change_flag: bool
    labels: jax.Array
    weights: jax.Array
    lgn_buffer: jax.Array
    is_noisy: bool = False
    trial_valid: bool = True


@dataclass
class IBLRLTaskState(AbstractTaskState):
    key: jax.Array
    circle_x: float
    lgn_buffer: jax.Array
    rest_steps: int
    n_trials: int
    n_success: int
    current_step: int
    n_correct_steps: int
    n_total_steps: int
    prev_action: int
    cumulative_steps: int
    pretrain_position_idx: int
    decision_buffer: jax.Array  # shape: (window_size, 3)
    decision_buffer_count: int
    pre_stim_steps: int


@dataclass
class AbstractTaskDataset(ABC):

    @abstractmethod
    def init_state(self, key) -> AbstractTaskState:
        raise NotImplementedError

    @abstractmethod
    def init_modulator(self, pop_size, init_reward) -> Any:
        raise NotImplementedError

    @abstractmethod
    def readout(self, state, spike_train) -> jax.Array:
        raise NotImplementedError

    @abstractmethod
    def decode_action(self, logits, threshold) -> jax.Array:
        raise NotImplementedError

    @abstractmethod
    def step(self, state, action) -> Tuple[AbstractTaskState, float, float]:
        raise NotImplementedError

    @abstractmethod
    def generate_input(self, state) -> Tuple[AbstractTaskState, jax.Array]:
        raise NotImplementedError


@dataclass
class BaseVCDTaskDataset(AbstractTaskDataset):
    """Base class for VCD (Visual Change Detection) tasks containing shared
    logic
    for LGN processing, spike handling, metrics, and history management.
    """

    out_indices: jax.Array
    layerwise_node_type: jax.Array
    lgn: lgn_model.LGN = pytree_field(static=True)
    from_lgn: bool = pytree_field(default=False, static=True)
    current_input: bool = pytree_field(default=True, static=True)
    intensity: float = pytree_field(default=0.5, static=True)
    pre_delay: int = pytree_field(default=30, static=True)
    im_slice: int = pytree_field(default=60, static=True)
    post_delay: int = pytree_field(default=90, static=True)
    # affect: rate coding resolution
    response_window_size: int = pytree_field(default=30, static=True)
    chunk_size: int = pytree_field(default=30, static=True)
    n_pre_chunks: int = pytree_field(default=3, static=True)
    n_resp_chunks: int = pytree_field(default=1, static=True)
    n_post_chunks: int = pytree_field(default=2, static=True)
    network_size: int = pytree_field(default=1000, static=True)
    n_trials: int = pytree_field(default=100, static=True)
    row_size: int = pytree_field(default=50, static=True)
    p_reappear: float = pytree_field(default=0.5, static=True)
    concurrent_fir_prop_thres: float = pytree_field(default=0.1, static=True)
    target_firing_rate: Optional[jnp.ndarray] = pytree_field(default=None,
                                                             static=False)
    huber_tau: Optional[jnp.ndarray] = pytree_field(default=None, static=False)
    label_inverse: bool = pytree_field(
        default=False,
        static=True)  # If True, the label will be inverted (0 -> 1, 1 -> 0)

    # Only used in observation
    firing_rate_history_window: int = pytree_field(
        default=20, static=True)  # Valid window length
    firing_rate_history: Optional[jnp.ndarray] = pytree_field(
        default=None, static=False)  # shape: (window_size,)
    firing_rate_count: int = pytree_field(
        default=0, static=False)  # valid firing rate count

    output_group1_indices: Optional[jax.Array] = pytree_field(default=None,
                                                              static=False)
    output_group2_indices: Optional[jax.Array] = pytree_field(default=None,
                                                              static=False)
    use_left_right_decode: bool = pytree_field(default=False, static=True)

    def build_segment_weight(self, not_first=1, scale=1.0):
        return jnp.concatenate(
            [
                jnp.zeros((self.n_pre_chunks,)),
                jnp.ones((self.n_resp_chunks,)) * not_first * scale,
                jnp.zeros((self.n_post_chunks,)),
            ],
            axis=0,
        )

    def build_segment_label(self, gt):
        return jnp.concatenate(
            [
                jnp.zeros((self.n_pre_chunks,)),
                jnp.ones((self.n_resp_chunks,)) * gt,
                jnp.zeros((self.n_post_chunks,)),
            ],
            axis=0,
        )

    @partial(jax.jit, static_argnames=("length"))
    def empty_video_buffer(self, length):
        """Create an empty video buffer with the specified length."""
        return jnp.zeros((length, 120, 240, 1), dtype=jnp.float32)

    def apply_lgn(self, video, prev_buffer=None):
        """Apply the LGN model to the video input to generate a spike train.
        Notice that the LGN model has temporal response,
        so the responses to a certain frame will be affected by the previous
        frames.
        When video buffer is None, the function will only process the current
        video input.
        When given a video buffer, the function will process the current video
        input and the previous video buffer.
        """
        video_length = video.shape[0]
        if prev_buffer is None:
            buffer = video
        else:
            # push the video input to the end of the buffer
            buffer = jnp.roll(prev_buffer, shift=-video_length, axis=0)
            buffer = buffer.at[-video_length:].set(video)

        spatial = self.lgn.spatial_response(buffer)
        firing_rates = self.lgn.firing_rates_from_spatial(*spatial)
        firing_rates = jnp.array(firing_rates)
        firing_rates = firing_rates[
            -video_length:]  # keep the last video_length
        p_val = 1 - jnp.exp(-firing_rates / 1000.0)
        input_spike_train = p_val * 1.3

        if prev_buffer is None:
            return input_spike_train
        else:
            return input_spike_train, buffer

    def reshape_and_mean(
        self,
        spike_train: jnp.ndarray,
        n_output: int = 30,
    ) -> jnp.ndarray:
        """Down sample the spike_train to obtain mean firing rate for each chunk

        Parameters:
        - spike_train: shape (seq_len, n_output)
        - n_output: number of output neurons

        Returns:
        - averaged output: shape (n_chunks, n_output), where n_chunks =
        ((seq_len - self.response_window_size) / self.chunk_size) +
        self.resp_chunks
        """
        pre_reshape_length = self.chunk_size * self.n_pre_chunks
        pre_reshaped = spike_train[:pre_reshape_length].reshape(
            (self.n_pre_chunks, self.chunk_size, n_output))
        pre_reshaped_mean = jnp.mean(pre_reshaped, axis=1)

        response_reshape_length = self.response_window_size
        response_reshape = spike_train[pre_reshape_length:pre_reshape_length +
                                       response_reshape_length].reshape((
                                           1,
                                           response_reshape_length,
                                           n_output,
                                       ))
        response_reshaped_mean = jnp.mean(response_reshape, axis=1)

        if self.n_post_chunks == 0:
            return jnp.concatenate([pre_reshaped_mean, response_reshaped_mean],
                                   axis=0)

        post_reshape_length = pre_reshape_length + response_reshape_length
        post_reshaped = spike_train[post_reshape_length:].reshape(
            (self.n_post_chunks, self.chunk_size, n_output))
        post_reshaped_mean = jnp.mean(post_reshaped, axis=1)

        return jnp.concatenate(
            [pre_reshaped_mean, response_reshaped_mean, post_reshaped_mean],
            axis=0)

    def readout(self, state, spike_train):
        weights = state.weights
        _seq_len, n_output = spike_train.shape[0], spike_train.shape[1]
        chunk_outputs = self.reshape_and_mean(spike_train, n_output=n_output)
        indices = jnp.argmax(weights)

        if self.use_left_right_decode:
            # Group 1: "change"
            group1_output = chunk_outputs[:, self.output_group1_indices]
            group1_selected = group1_output[indices]
            group1_rate = jnp.mean(group1_selected)

            # Group 2: "no change"
            group2_output = chunk_outputs[:, self.output_group2_indices]
            group2_selected = group2_output[indices]
            group2_rate = jnp.mean(group2_selected)

            return (group1_rate, group2_rate)
        else:
            selected_output = chunk_outputs[:, self.out_indices]
            selected_output = selected_output[indices]
            return selected_output

    def decode_action(self, logits, threshold):
        if self.use_left_right_decode:
            group1_rate, group2_rate = logits
            predictions = (group1_rate
                           > group2_rate * threshold).astype(jnp.float32)
            return predictions
        else:
            predictions = jnp.mean(logits) > threshold
            return predictions.astype(jnp.float32)

    def step(self, state, action):
        labels = state.labels
        weights = state.weights
        indices = jnp.argmax(weights)
        selected_label = labels[indices].astype(jnp.float32)
        correct = (action == selected_label).astype(jnp.float32)
        score = jnp.where(state.trial_valid, correct, jnp.nan)
        return state, correct, score

    def init_modulator(self, pop_size, init_reward):
        # initialize the a modulator for each individual in the population
        modulator = Modulator.empty(window_size=20, init_reward=init_reward)
        # life the int or float values in the modulator to jnp.array
        modulator = jax.tree.map(
            lambda x: jnp.array(x) if isinstance(x, (int, float)) else x,
            modulator,
        )
        # add the population dimension to the modulator
        modulator = jax.tree.map(
            lambda x: jnp.broadcast_to(x, (pop_size, *x.shape)), modulator)
        return modulator


@dataclass
class VCDGratingTaskDataset(BaseVCDTaskDataset):
    """VCD grating task"""

    angle_window: int = pytree_field(default=600, static=True)  # degree * 10
    abs_tolerance: int = pytree_field(default=10, static=True)
    exact_same_input: bool = pytree_field(
        default=True,
        static=True
        # If enable, "no change" input will be exactly the same as the previous
        # input, otherwise, it will be a new input with the same orientation.
    )

    def init_state(self, key):
        key, img_key = jax.random.split(key, 2)
        total_chunks = self.n_pre_chunks + self.n_resp_chunks + self.n_post_chunks
        lgn_buffer = self.empty_video_buffer(self.chunk_size * 5 * 4)
        return VCDGratingTaskState(
            key=key,
            prev_orientation=jnp.array(90.0),
            prev_img_key=img_key,
            change_flag=False,
            labels=jnp.zeros((total_chunks,)),
            weights=jnp.zeros((total_chunks,)),
            lgn_buffer=lgn_buffer,
        )

    def generate_input(self, state):
        key, seq_key = jax.random.split(state.key, 2)
        change_flag, orientation = self.next_input_sequence(
            seq_key, state.prev_orientation)
        video, label, weight, img_key = self.generate_single_input(
            state.prev_img_key, change_flag, orientation)

        spikes, lgn_buffer = self.apply_lgn(video, state.lgn_buffer)

        trial_valid = jnp.bool_(jnp.max(weight) > 0)

        new_state = state.replace(
            key=key,
            prev_orientation=orientation,
            prev_img_key=img_key,
            change_flag=change_flag,
            labels=label,
            weights=weight,
            lgn_buffer=lgn_buffer,
            trial_valid=trial_valid,
        )

        return new_state, spikes

    def next_input_sequence(self, key, prev_orientation: float):
        """Generate the next change flags and orientations for the VCD task.
        Generator is a numpy random generator.
        """
        change_flag_key, orientation_key = jax.random.split(key, 2)
        change_flag = jax.random.uniform(change_flag_key) > self.p_reappear
        orientation = (90 + jnp.round(
            jax.random.uniform(orientation_key, minval=-0.5, maxval=0.5) *
            self.angle_window) / 10)
        # force the orientation to be at least abs_tolerance away from the
        # previous orientation,
        # while also ensuring it is within the angle window
        orientation = jnp.where(
            jnp.isclose(orientation, prev_orientation, atol=self.abs_tolerance),
            jnp.where(
                prev_orientation < 90,
                prev_orientation + self.abs_tolerance,
                prev_orientation - self.abs_tolerance,
            ),
            orientation,
        )

        # if change_flag is True, use the new orientation, otherwise keep the
        # previous orientation
        orientation = jnp.where(
            change_flag,
            orientation,
            prev_orientation,
        )
        return change_flag, orientation

    @jax.jit
    def generate_single_input(self, key, change_flag, orientation):
        """Generate a single video input without comparison (for the first
        input).
        """
        new_key = jax.random.split(key, 1)[0]  # advance the key
        assert new_key.shape == key.shape
        if self.exact_same_input:
            # use the new key only if change_flag is True
            key = jnp.where(change_flag, new_key, key)
        else:
            key = new_key

        # Generate drifting grating stimulus
        stim_key, current_input_key = jax.random.split(key)

        img = self.make_drifting_grating_stimulus(
            stim_key,
            row_size=120,
            col_size=240,
            moving_flag=False,
            image_duration=self.im_slice,
            cpd=0.05,
            temporal_f=2,
            theta=orientation,
            phase=None,
            contrast=1.0,
        )

        tiled_img = img[..., None] - 0.5
        pre_period = jnp.zeros((self.pre_delay,) + tiled_img.shape[1:],
                               dtype=tiled_img.dtype)
        post_period = jnp.zeros((self.post_delay,) + tiled_img.shape[1:],
                                dtype=tiled_img.dtype)
        video = jnp.concatenate([pre_period, tiled_img, post_period], axis=0)

        gt = jnp.where(
            change_flag,
            jnp.where(self.label_inverse, 0.0, 1.0),
            jnp.where(self.label_inverse, 1.0, 0.0),
        )
        label = self.build_segment_label(gt)

        weight = self.build_segment_weight(not_first=1)

        return video, label, weight, key

    def make_drifting_grating_stimulus(
        self,
        key,
        row_size=120,
        col_size=240,
        moving_flag=True,
        image_duration=100,
        cpd=0.05,
        temporal_f=2,
        theta=45,
        phase=None,
        contrast=1.0,
    ):
        row_size = row_size * 2
        col_size = col_size * 2
        frame_rate = 1000  # Hz
        t_max = image_duration / 1000
        if phase is None:
            key, subkey = jax.random.split(key)
            phase = jax.random.uniform(subkey, shape=(1,)) * 180
        assert contrast <= 1, "Contrast must be <= 1"
        assert contrast > 0, "Contrast must be > 0"

        physical_spacing = 1.0 / (cpd * 10)
        n_rows = int(row_size / physical_spacing)
        n_cols = int(col_size / physical_spacing)
        row_range = jnp.linspace(0, row_size, n_rows, endpoint=True)
        col_range = jnp.linspace(0, col_size, n_cols, endpoint=True)
        numberFramesNeeded = int(round(frame_rate * t_max))
        time_range = jnp.linspace(0, t_max, numberFramesNeeded, endpoint=True)

        tt, yy, xx = jnp.meshgrid(time_range,
                                  row_range,
                                  col_range,
                                  indexing="ij")
        thetaRad = jnp.pi * (180 - theta) / 180.0
        phaseRad = jnp.pi * (180 - phase) / 180.0
        xy = xx * jnp.cos(thetaRad) + yy * jnp.sin(thetaRad)
        data = contrast * jnp.sin(2 * jnp.pi *
                                  (cpd * xy + temporal_f * tt) + phaseRad)
        if moving_flag:
            return data.astype(jnp.float32)
        else:
            result = jnp.tile(data[0].astype(jnp.float32)[None, ...],
                              (image_duration, 1, 1))
            return result


@dataclass
class VCDNITaskDataset(BaseVCDTaskDataset):
    """VCD natural image task with support for three ablation dimensions:

    Ablation 1 - Unseen image generalization:
        Provide ``image_indices`` to restrict which images are used.
        Training: image_indices = jnp.array([0, 10, 20, ...])  (seen)
        Testing:  image_indices = jnp.array([1, 11, 21, ...])  (unseen)

    Ablation 2 - Noise sensitivity:
        Set ``ablation_noise=True`` and ``noise_scale > 0``.
        When a "change" coin flip is True:
          - If currently clean → add Gaussian noise to the *same* image
          - If currently noisy → switch to a *new* clean image
        This tests whether the network conflates noise with identity change.

    Ablation 3 - Input noise robustness (test-time only):
        Set ``input_noise_scale > 0``.
        Additive Gaussian noise is applied UNCONDITIONALLY to every image,
        without changing the task logic (change detection by image identity).
        Training uses clean images; testing uses noisy images to evaluate
        the generalization ability of the discovered plasticity rule.
    """

    natural_img: Optional[jnp.ndarray] = pytree_field(default=None, static=True)
    difficulty_level: int = pytree_field(default=1, static=True)
    n_valid: int = pytree_field(default=10, static=True)
    # Override defaults
    firing_rate_history_window: int = pytree_field(default=100, static=True)

    # --- Ablation 1: Unseen image generalization ---
    ablation_unseen_images: bool = pytree_field(default=False, static=True)
    image_indices: Optional[jnp.ndarray] = pytree_field(default=None,
                                                        static=True)

    # --- Ablation 2: Noise sensitivity (noise IS the change signal) ---
    ablation_noise: bool = pytree_field(default=False, static=True)
    noise_scale: float = pytree_field(default=0.0, static=True)

    # --- Ablation 3: Input noise robustness (test-time only) ---
    # Additive Gaussian noise std on [0,1]-normalised images.
    # Does NOT change task logic; simply degrades visual input quality.
    input_noise_scale: float = pytree_field(default=0.0, static=True)

    def _get_step(self):
        """Index step size determined by difficulty_level."""
        return 10 // self.difficulty_level

    def init_state(self, key):
        key, subkey = jax.random.split(key)

        if self.image_indices is not None:
            n = self.image_indices.shape[0]
            idx = jax.random.randint(subkey, (), 0, n)
            prev_index = self.image_indices[idx]
        else:
            step = self._get_step()
            prev_index = jax.random.randint(subkey, (), 0, self.n_valid) * step

        total_chunks = self.n_pre_chunks + self.n_resp_chunks + self.n_post_chunks
        lgn_buffer = self.empty_video_buffer(self.chunk_size * 5 * 4)
        return VCDNITaskState(
            key=key,
            prev_index=prev_index,
            change_flag=False,
            labels=jnp.zeros((total_chunks,)),
            weights=jnp.zeros((total_chunks,)),
            lgn_buffer=lgn_buffer,
            is_noisy=jnp.bool_(False),
        )

    def generate_input(self, state):
        key, seq_key, noise_key = jax.random.split(state.key, 3)

        (change_flag, next_index, is_noisy,
         image_changed) = self.next_input_sequence(seq_key, state.prev_index,
                                                   state.is_noisy)

        video, label, weight = self.generate_single_input(
            change_flag, next_index, is_noisy, noise_key, image_changed)

        spikes, lgn_buffer = self.apply_lgn(video, state.lgn_buffer)

        if self.ablation_noise:
            cond1 = ~image_changed
            cond2 = jnp.bool_(jnp.max(weight) > 0)
            trial_valid = jnp.bool_(cond1 & cond2)
        else:
            trial_valid = jnp.bool_(jnp.max(weight) > 0)

        new_state = state.replace(
            key=key,
            prev_index=next_index,
            change_flag=change_flag,
            labels=label,
            weights=weight,
            lgn_buffer=lgn_buffer,
            is_noisy=is_noisy,
            trial_valid=trial_valid,
        )

        return new_state, spikes

    def next_input_sequence(self, key, prev_index, prev_is_noisy=False):
        """Generate the next change flag and image index.
        NOTE: This method is IDENTICAL for normal and input_noise_scale
        ablation.
        The input_noise_scale ablation only affects generate_single_input.
        """
        change_flag_key, img_key = jax.random.split(key, 2)

        if self.ablation_noise:
            is_noisy = ~prev_is_noisy

            image_change = jax.random.uniform(change_flag_key) > jnp.minimum(
                (self.p_reappear + 0.3), 0.8)

            step = self._get_step()
            new_index = jax.random.randint(img_key, (), 0, self.n_valid) * step
            new_index = jnp.where(
                new_index == prev_index,
                (new_index + step) % (self.n_valid * step),
                new_index,
            )

            next_index = jnp.where(image_change, new_index, prev_index)
            change_flag = image_change
            return change_flag, next_index, is_noisy, image_change

        else:
            change_flag = jax.random.uniform(change_flag_key) > self.p_reappear

            if self.image_indices is not None:
                n = self.image_indices.shape[0]
                rand_pos = jax.random.randint(img_key, (), 0, n)
                candidate = self.image_indices[rand_pos]
                new_index = jnp.where(
                    candidate == prev_index,
                    self.image_indices[(rand_pos + 1) % n],
                    candidate,
                )
            else:
                step = self._get_step()
                new_index = jax.random.randint(img_key,
                                               (), 0, self.n_valid) * step
                new_index = jnp.where(
                    new_index == prev_index,
                    (new_index + step) % (self.n_valid * step),
                    new_index,
                )

            next_index = jnp.where(change_flag, new_index, prev_index)
            is_noisy = jnp.bool_(False)
            image_change = jnp.bool_(False)

            return change_flag, next_index, is_noisy, image_change

    @jax.jit
    def generate_single_input(self,
                              change_flag,
                              img_index,
                              is_noisy=False,
                              noise_key=None,
                              image_change=False):
        """Generate a single video input for the given image index.

        Ablation 2 (ablation_noise): When enabled and is_noisy=True, additive
        Gaussian noise with std ``noise_scale`` is applied conditionally,
        and noise itself serves as the "change" signal.

        Ablation 3 (input_noise_scale): When > 0, additive Gaussian noise with
        std ``input_noise_scale`` is applied UNCONDITIONALLY to every image,
        AFTER the ablation_noise processing (if any). Task logic (labels,
        weights, change_flag) is completely unaffected.
        """
        img = self.natural_img[img_index, :, :]
        img = img.astype(jnp.float32) / 255.0

        # --- Ablation 2: task-level noise (noise IS the change signal) ---
        if self.ablation_noise:
            noise = jax.random.normal(noise_key,
                                      shape=img.shape) * self.noise_scale
            img = jnp.where(is_noisy, jnp.clip(img + noise, 0.0, 1.0), img)

        # --- Ablation 3: unconditional input noise (test-time robustness) ---
        # Applied to EVERY image regardless of change_flag or is_noisy.
        # Does NOT affect labels, weights, or trial_valid.
        if self.input_noise_scale > 0.0:
            input_noise_key = jax.random.fold_in(noise_key, 12345)
            input_noise = (jax.random.normal(input_noise_key, shape=img.shape) *
                           self.input_noise_scale)
            img = jnp.clip(img + input_noise, 0.0, 1.0)

        img = jnp.tile(img[None, ...], (self.im_slice, 1, 1))
        tiled_img = (img[..., None] - 0.5) * self.intensity / 0.5

        pre_period = jnp.zeros((self.pre_delay,) + tiled_img.shape[1:],
                               dtype=tiled_img.dtype)
        post_period = jnp.zeros((self.post_delay,) + tiled_img.shape[1:],
                                dtype=tiled_img.dtype)
        video = jnp.concatenate([pre_period, tiled_img, post_period], axis=0)

        gt = jnp.where(
            change_flag,
            jnp.where(self.label_inverse, 0.0, 1.0),
            jnp.where(self.label_inverse, 1.0, 0.0),
        )
        label = self.build_segment_label(gt)

        if self.ablation_noise:
            scale = jnp.where(image_change, 0.0, 1.0)
            weight = self.build_segment_weight(not_first=1, scale=scale)
        else:
            weight = self.build_segment_weight(not_first=1)

        return video, label, weight


@dataclass
class IBLRLTaskDataset(AbstractTaskDataset):
    """IBL RL Task
    V1 network needs to move a circle to the center of the image by making
    binary decisions at each timestep.
    """

    out_indices: jax.Array
    output_group1_indices: jax.Array
    output_group2_indices: jax.Array

    lgn: lgn_model.LGN = pytree_field(static=True)
    decision_window_size: int = pytree_field(default=3, static=True)
    concurrent_fir_prop_thres: float = pytree_field(default=0.1, static=True)

    # Inter-trial buffer parameters
    pre_delay_steps: int = pytree_field(default=1, static=True)
    n_pre_stim_steps: int = pytree_field(default=2, static=True)

    # Decoding parameters
    use_left_right_decode: bool = pytree_field(default=True, static=True)

    # Image and circle parameters
    row_size: int = pytree_field(default=120, static=True)
    col_size: int = pytree_field(default=240, static=True)
    circle_diameter: int = pytree_field(default=60, static=True)
    additional_sti_gain: float = pytree_field(default=6.0, static=True)
    pretrain: bool = pytree_field(default=False, static=True)
    fixed_grating_patch: jnp.ndarray = pytree_field(default=None, static=True)

    # Play a video of fixed length at each timestep
    # then take action, update position, and play next video
    video_length: int = pytree_field(default=50, static=True)

    # Length of LGN temporal buffer
    lgn_buffer_length: int = pytree_field(default=150, static=True)

    # Grating stimulus parameters
    cpd: float = pytree_field(default=0.05, static=True)
    temporal_f: float = pytree_field(default=2.0, static=True)
    contrast: float = pytree_field(default=1.0, static=True)
    phase: float = pytree_field(default=45.0, static=True)
    dynamics: bool = pytree_field(default=False, static=True)

    # How many pixels to move per action,
    move_step_size: int = pytree_field(default=1, static=True)
    max_steps_per_trial: int = pytree_field(default=20, static=True)
    # Distance from center to be considered "centered"
    center_tolerance: int = pytree_field(default=57, static=True)
    optimal_step_num: int = pytree_field(default=3, static=True)

    # TODO: grating_angle can be randomized
    # Fixed grating angle
    grating_angle: float = pytree_field(default=45.0, static=True)

    # Reward parameters
    reward_scale: float = pytree_field(default=1.0, static=True)

    # Network parameters
    network_size: int = pytree_field(default=1000, static=True)

    # Bio-data
    target_firing_rate: Optional[jnp.ndarray] = pytree_field(default=None,
                                                             static=False)

    def init_state(self, key):
        position_key, grating_key, key = jax.random.split(key, 3)
        circle_x = self._init_env(position_key)
        lgn_buffer = self.empty_video_buffer()

        return IBLRLTaskState(
            key=key,
            circle_x=circle_x,
            lgn_buffer=lgn_buffer,
            rest_steps=self.pre_delay_steps,
            n_trials=0,
            n_success=0,
            current_step=0,
            n_correct_steps=0,
            n_total_steps=0,
            prev_action=0,
            cumulative_steps=0,
            pretrain_position_idx=0,
            decision_buffer=jnp.zeros((self.decision_window_size, 3),
                                      dtype=jnp.float32),
            decision_buffer_count=0,
            pre_stim_steps=self.n_pre_stim_steps,
        )

    def __post_init__(self):
        if self.fixed_grating_patch is None:
            object.__setattr__(self, "fixed_grating_patch",
                               self._create_fixed_patch())

    def _create_fixed_patch(self):
        """Pre-generate a fixed circular grating patch."""
        circle_radius = self.circle_diameter // 2

        grating_full = self.make_grating_pattern(
            row_size=self.circle_diameter,
            col_size=self.circle_diameter,
            cpd=self.cpd,
            theta=self.grating_angle,
            phase=self.phase,
            contrast=self.contrast,
        )

        y_local = jnp.arange(self.circle_diameter) - circle_radius
        x_local = jnp.arange(self.circle_diameter) - circle_radius
        yy, xx = jnp.meshgrid(y_local, x_local, indexing="ij")
        mask = (jnp.sqrt(xx**2 + yy**2) <= circle_radius).astype(jnp.float32)

        patch = grating_full * mask * self.additional_sti_gain
        return patch

    def _init_env(self, position_key):
        # TODO: Randomize starting position more widely for difficulty
        on_left = jax.random.uniform(position_key) < 0.5
        init_pos_offset = self.col_size / 4
        circle_x = jnp.where(
            on_left,
            init_pos_offset,  # Mid of the left panel
            self.col_size - init_pos_offset,  # Mid of the right panel
        )
        return circle_x

    def _init_env_pretrain(self, position_idx):
        """Initialize environment for pretrain mode"""
        # Generate all valid positions (10, 20, ..., 230 excluding [80, 90, ...,
        # 160])
        valid_positions = jnp.concatenate([
            jnp.arange(
                self.col_size // 4 - self.optimal_step_num + 1,
                self.col_size // 4 + self.optimal_step_num,
                1,
            ),
            jnp.arange(
                self.col_size // 4 * 3 - self.optimal_step_num + 1,
                self.col_size // 4 * 3 + self.optimal_step_num,
                1,
            ),
        ])

        # Cycle through positions
        idx = position_idx % len(valid_positions)
        circle_x = valid_positions[idx].astype(jnp.float32)
        return circle_x

    def _get_optimal_action(self, circle_x):
        """Get the optimal action to move the circle towards the center.

        Returns:
        - optimal_action: 0 (move left) or 1 (move right)
        """
        center_x = self.col_size // 2
        optimal_action = (circle_x < center_x).astype(jnp.int16)
        return optimal_action

    def _is_action_correct(self, circle_x, action):
        """Check if the taken action is the optimal action.

        Returns:
        - is_correct: bool, True if action is optimal, False otherwise
        """
        optimal_action = self._get_optimal_action(circle_x)
        return action == optimal_action

    def step(self, state, action):
        if self.pretrain:
            return self._step_pretrain(state, action)
        else:
            return self._step_normal(state, action)

    def _step_pretrain(self, state, action):
        """Pretrain step: each step is a single trial.
        Stimulus appears at fixed positions, agent makes one decision per
        position.
        """
        is_resting = state.rest_steps > 0
        is_pre_stim = (~is_resting) & (state.pre_stim_steps > 0)
        is_active = (~is_resting) & (~is_pre_stim)

        # Check if action is correct (moving towards center)
        is_correct = self._is_action_correct(state.circle_x, action)

        # In pretrain mode, each step is a trial
        # Calculate reward based on correctness
        # Only reward if active
        reward = jnp.where(
            is_active,
            jnp.where(is_correct, 1.0 * self.reward_scale,
                      -1.0 * self.reward_scale),
            0.0,
        )

        score = jnp.where(is_active, is_correct.astype(jnp.float32), 0.0)

        # Update counters only when active
        n_correct_increment = jnp.where(is_active, is_correct.astype(jnp.int32),
                                        0)
        next_n_correct_steps = state.n_correct_steps + n_correct_increment

        n_total_increment = jnp.where(is_active, 1, 0)
        next_n_total_steps = state.n_total_steps + n_total_increment

        # Each non-resting step is a trial
        n_trials_increment = jnp.where(is_active, 1, 0)
        next_n_trials = state.n_trials + n_trials_increment

        n_success_increment = jnp.where(is_active, is_correct.astype(jnp.int32),
                                        0)
        next_n_success = state.n_success + n_success_increment

        # Move to next position after each non-resting step
        next_pretrain_position_idx = jnp.where(
            is_active,
            state.pretrain_position_idx +
            jax.random.randint(state.key, (), 1, 12),
            state.pretrain_position_idx,
        )

        # Get next circle position
        next_circle_x = self._init_env_pretrain(next_pretrain_position_idx)
        # Only update circle_x if active (moving to next trial)
        next_circle_x = jnp.where(is_active, next_circle_x, state.circle_x)

        # Update rest steps
        # If active, trial ended -> go to rest
        # If resting, decrement
        # If pre-stim, rest stays 0
        next_rest_steps = jnp.where(
            is_active,
            self.pre_delay_steps,
            jnp.where(is_resting, jnp.maximum(state.rest_steps - 1, 0), 0),
        )

        # Update pre-stim steps
        # If rest just finished (rest 1->0), start pre-stim
        rest_finished = is_resting & (next_rest_steps == 0)
        next_pre_stim_steps = jnp.where(
            rest_finished,
            self.n_pre_stim_steps,
            jnp.where(
                is_pre_stim,
                jnp.maximum(state.pre_stim_steps - 1, 0),
                state.pre_stim_steps,
            ),
        )

        new_key = jax.random.split(state.key)[0]

        # Reset decision buffer after each trial (step)
        # But NOT during pre-stim accumulation
        should_reset_buffer = is_active
        next_decision_buffer = jnp.where(
            should_reset_buffer,
            jnp.zeros((self.decision_window_size, 3), dtype=jnp.float32),
            state.decision_buffer,
        )
        next_decision_buffer_count = jnp.where(
            should_reset_buffer,
            0,
            state.decision_buffer_count,
        )

        new_state = state.replace(
            key=new_key,
            circle_x=next_circle_x,
            rest_steps=next_rest_steps,
            n_trials=next_n_trials,
            n_success=next_n_success,
            current_step=0,  # Not used in pretrain
            n_correct_steps=next_n_correct_steps,
            n_total_steps=next_n_total_steps,
            prev_action=action,
            cumulative_steps=state.cumulative_steps,  # Not used in pretrain
            pretrain_position_idx=next_pretrain_position_idx,
            decision_buffer=next_decision_buffer,
            decision_buffer_count=next_decision_buffer_count,
            pre_stim_steps=next_pre_stim_steps,
        )

        return new_state, reward, score

    def _step_normal(self, state, action):
        """Original step logic for non-pretrain mode."""
        is_resting = state.rest_steps > 0
        is_pre_stim = (~is_resting) & (state.pre_stim_steps > 0)
        is_active = (~is_resting) & (~is_pre_stim)

        is_correct = self._is_action_correct(state.circle_x, action)

        next_circle_x, reward = self.env_step(state.circle_x, action)

        # If the circle reaches the center or fail,
        # then reset the position to start a new round
        # ====== success condition ======
        success = jnp.abs(next_circle_x -
                          self.col_size // 2) <= self.center_tolerance

        # ====== fail condition ======
        out_of_bounds = (next_circle_x - self.center_tolerance <= 0) | (
            next_circle_x >= self.col_size - self.center_tolerance)

        next_current_step = state.current_step + 1
        timeout = next_current_step > self.max_steps_per_trial

        # A trial ends when success, out of bounds, or timeout occurs (and
        # active)
        trial_ended = (success | out_of_bounds | timeout) & is_active

        # Count the step per trial
        trial_steps = jnp.where(
            (timeout | out_of_bounds),
            self.
            # Fail (timeout or out of bounds): max steps as penalty
            max_steps_per_trial,
            next_current_step,
        )

        steps_increment = jnp.where(trial_ended, trial_steps, 0)
        next_cumulative_steps = state.cumulative_steps + steps_increment

        # Reset environment if trial ended
        new_key, reset_key = jax.random.split(state.key)
        reset_circle_x = self._init_env(reset_key)
        # If trial ended, next x is reset x.
        # If pre-stim, next x is current x (static).
        # If resting, next x is current x (static, gray).
        # If active and not ended, next x is calculated x.
        next_circle_x = jnp.where(
            is_active,
            jnp.where(trial_ended, reset_circle_x, next_circle_x),
            state.circle_x,
        )

        # Reset current step if trial ended
        # If pre-stim, current_step is 0
        # If resting, current_step is state.current_step (which is usually 0
        # after reset)
        next_current_step = jnp.where(
            is_active,
            jnp.where(trial_ended, 0, next_current_step),
            jnp.where(is_pre_stim, 0, state.current_step),
        )

        # Update counters only when active
        # trial count increments when trial ends
        n_trials_increment = jnp.where(trial_ended, 1, 0)
        next_n_trials = state.n_trials + n_trials_increment

        # success count increments only on success
        n_success_increment = jnp.where(trial_ended & success, 1,
                                        0)  # Success only if active & success
        next_n_success = state.n_success + n_success_increment

        n_correct_increment = jnp.where(is_active, is_correct.astype(jnp.int32),
                                        0)
        next_n_correct_steps = state.n_correct_steps + n_correct_increment

        n_total_increment = jnp.where(is_active, 1, 0)
        next_n_total_steps = state.n_total_steps + n_total_increment

        reward = jnp.where(is_active, reward, 0.0)
        # Apply timeout penalty
        reward = jnp.where(
            trial_ended & timeout & ~success & ~out_of_bounds,
            -1.0 * self.reward_scale,
            reward,
        )

        score = jnp.where(is_active, is_correct.astype(jnp.float32), 0.0)

        # Reset rest steps if reached center or fail
        # If active trial ended -> pre_delay_steps
        # If resting -> decrement
        # If pre-stim -> 0
        next_rest_steps = jnp.where(
            trial_ended,
            self.pre_delay_steps,
            jnp.where(is_resting, jnp.maximum(state.rest_steps - 1, 0), 0),
        )

        # Update pre_stim_steps
        # If rest just finished (rest 1->0), start pre-stim
        rest_finished = is_resting & (next_rest_steps == 0)
        next_pre_stim_steps = jnp.where(
            rest_finished,
            self.n_pre_stim_steps,
            jnp.where(
                is_pre_stim,
                jnp.maximum(state.pre_stim_steps - 1, 0),
                jnp.where(trial_ended, self.n_pre_stim_steps,
                          state.pre_stim_steps),
            ),
        )
        # next_pre_stim_steps logic:
        # 1. If rest_finished (transition Rest->PreStim): n_pre_stim_steps.
        # 2. Else if is_pre_stim (transition PreStim->Active or
        # PreStim->PreStim): pre_stim_steps - 1.
        # 3. Else (Active or Resting):
        # If trial_ended (Active->Rest): n_pre_stim_steps (Prepare for after
        # rest).
        #    Else: state.pre_stim_steps (Hold).
        # If Active->Rest (trial ended): next_rest > 0. next_pre_stim = N.
        # Next step: is_resting=True.
        # Logic: if rest_finished? No. if is_pre_stim? No.
        # Else: if trial_ended? No (is_resting is true, trial_ended requires
        # active).
        # So state.pre_stim_steps (which is N).
        # So it holds N during rest. Correct.

        next_decision_buffer = jnp.where(
            trial_ended,
            jnp.zeros((self.decision_window_size, 3), dtype=jnp.float32),
            state.decision_buffer,
        )
        next_decision_buffer_count = jnp.where(
            trial_ended,
            0,
            state.decision_buffer_count,
        )

        new_state = state.replace(
            key=new_key,
            circle_x=next_circle_x,
            rest_steps=next_rest_steps,
            n_trials=next_n_trials,
            n_success=next_n_success,
            current_step=next_current_step,
            n_correct_steps=next_n_correct_steps,
            n_total_steps=next_n_total_steps,
            prev_action=action,
            cumulative_steps=next_cumulative_steps,
            pretrain_position_idx=state.pretrain_position_idx,
            decision_buffer=next_decision_buffer,
            decision_buffer_count=next_decision_buffer_count,
            pre_stim_steps=next_pre_stim_steps,
        )
        return new_state, reward, score

    def accumulate_spikes(self, state, spikes):
        """Accumulate spike counts over the current time window.

        Parameters:
        - state: IBLRLTaskState
        - spikes: (T, n_neurons) spike train of current window

        Returns:
        - new_state: the updated state with accumulated spikes
        """
        # Calculate mean firing rate per neuron for the current step (chunk)
        # spikes: (T, n_neurons), where T is usually video_length
        step_mean_rate = jnp.mean(spikes, axis=0)

        # Reshape to 3 decision variables
        d1, d2, d3 = self.reshape_spikes_for_decision(step_mean_rate)
        decision_vec = jnp.stack([d1, d2, d3])

        # Push to decision buffer (sliding window)
        # Shift everything left (index 0 goes to end, but we want to drop index
        # 0)
        # jnp.roll(x, -1, axis=0) moves x[1] to x[0], x[2] to x[1], ..., x[0] to
        # x[-1]
        new_buffer = jnp.roll(state.decision_buffer, shift=-1, axis=0)
        # Replace the last element (which is the old x[0]) with new data
        new_buffer = new_buffer.at[-1].set(decision_vec)

        new_count = jnp.minimum(state.decision_buffer_count + 1,
                                self.decision_window_size)

        new_state = state.replace(
            decision_buffer=new_buffer,
            decision_buffer_count=new_count,
        )
        return new_state

    def reset_spike_accumulator(self, state):
        """Reset spike accumulator at the beginning of a new trial."""
        return state.replace(
            decision_buffer=jnp.zeros((self.decision_window_size, 3),
                                      dtype=jnp.float32),
            decision_buffer_count=0,
        )

    def get_average_steps_per_trial(self, state):
        """Calculate the average number of steps per trial.
        Lower is better. Failed trials contribute max_steps_per_trial.

        Inputs:
        - state: IBLRLTaskState
        Returns:
        - avg_steps: average steps per trial (to be minimized)
        """
        n_trials_safe = jnp.maximum(state.n_trials, 1)
        return state.cumulative_steps / n_trials_safe

    def get_normalized_step_efficiency(self, state):
        """Calculate normalized step efficiency score.
        Returns a value in [0, 1] where higher is better.

        Inputs:
        - state: IBLRLTaskState
        Returns:
        - efficiency: normalized efficiency score (higher is better, for fitness
        maximization)
        """
        avg_steps = self.get_average_steps_per_trial(state)
        # Optimal steps to reach center from initial position
        optimal_steps = self.optimal_step_num

        # Normalize: efficiency = optimal / actual (capped at 1.0)
        # When avg_steps = optimal_steps, efficiency = 1.0
        # When avg_steps = max_steps_per_trial, efficiency = optimal / max
        efficiency = optimal_steps / jnp.maximum(avg_steps, optimal_steps)
        return efficiency

    def get_step_accuracy(self, state):
        """Calculate the accuracy of correct steps.

        Inputs:
        - state: IBLRLTaskState
        Returns:
        - accuracy: ratio of correct steps to total steps
        """
        n_total_safe = jnp.maximum(state.n_total_steps, 1)
        return state.n_correct_steps / n_total_safe

    def get_success_rate(self, state):
        """Calculate the success rate of trials.

        Inputs:
        - state: IBLRLTaskState
        Returns:
        - success_rate: ratio of successful trials to total trials
        """
        n_trials_safe = jnp.maximum(state.n_trials, 1)
        return state.n_success / n_trials_safe

    def generate_input(self, state):
        """Generate input spikes for the current timestep.

        Inputs:
        - state: IBLRLTaskState
        """
        is_resting = state.rest_steps > 0
        is_new_trial = state.current_step == 0

        video = self.generate_video(state.key, state.circle_x,
                                    state.prev_action, is_new_trial)

        # Generate gray video during resting period
        gray_video = jnp.zeros_like(video)
        video = jnp.where(is_resting, gray_video, video)

        spikes, new_buffer = self.apply_lgn(video, state.lgn_buffer)

        new_key = jax.random.split(state.key)[0]
        new_state = state.replace(
            key=new_key,
            lgn_buffer=new_buffer,
        )

        return new_state, spikes

    def generate_video(self, key, circle_x, action, is_new_trial):
        """Generate a video sequence based on action

        Parameters:
        - key: random key
        - circle_x: x-coordinate of circle center
        - action: 0 (move left) or 1 (move right)
        - is_new_trial: bool, whether this is the first step of a new trial

        Returns:
        - video: (video_length, row_size, col_size, 1)
        """
        delta_x = jnp.where(
            is_new_trial,
            0,
            jnp.where(action == 0, -self.move_step_size, self.move_step_size),
        )

        t = jnp.linspace(0, 1, self.video_length)
        t = jnp.where(
            self.dynamics,
            t,
            jnp.ones_like(t),
        )
        positions = circle_x + t * delta_x

        def make_frame(pos):
            return self.generate_frame(key, pos)

        video = jax.vmap(make_frame)(positions)
        return video

    def generate_frame(self, key, circle_x):
        """Generate a single frame by placing pre-computed patch at circle_x
        position.
        """
        frame = jnp.zeros((self.row_size, self.col_size), dtype=jnp.float32)

        circle_radius = self.circle_diameter // 2
        circle_y = self.row_size // 2

        # Calculate top-left corner for patch placement
        top = circle_y - circle_radius
        left = (circle_x - circle_radius).astype(jnp.int32)

        frame = jax.lax.dynamic_update_slice(frame, self.fixed_grating_patch,
                                             (top, left))

        # Add a black vertical line in the center as reference
        center_col = self.col_size // 2
        frame = frame.at[:, center_col].set(0.0)

        return frame[..., None]

    def make_grating_pattern(self, row_size, col_size, cpd, theta, phase,
                             contrast):
        """Generate a static grating pattern.
        Similar to make_drifting_grating_stimulus but for a single frame.

        Returns:
        - pattern: (row_size, col_size) with values in [-contrast, contrast]
        """
        row_size = row_size * 2
        col_size = col_size * 2

        physical_spacing = 1.0 / (cpd * 10)
        n_rows = int(row_size / physical_spacing)
        n_cols = int(col_size / physical_spacing)

        row_range = jnp.linspace(0, row_size, n_rows, endpoint=True)
        col_range = jnp.linspace(0, col_size, n_cols, endpoint=True)

        yy, xx = jnp.meshgrid(row_range, col_range, indexing="ij")

        theta_rad = jnp.pi * (180 - theta) / 180.0
        phase_rad = jnp.pi * (180 - phase) / 180.0

        xy = xx * jnp.cos(theta_rad) + yy * jnp.sin(theta_rad)
        pattern = contrast * jnp.sin(2 * jnp.pi * cpd * xy + phase_rad)

        return pattern.astype(jnp.float32)

    @jax.jit
    def env_step(self, circle_x, action):
        """Execute one timestep of the environment.

        Parameters:
        - circle_x: current x-coordinate of circle center
        - action: 0 (move left) or 1 (move right)

        Returns:
        - next_circle_x: updated circle position
        - reward: immediate reward
        """

        # Update circle position based on action
        # action 0: move left, action 1: move right
        delta_x = jnp.where(action == 0, -self.move_step_size,
                            self.move_step_size)
        next_circle_x = circle_x + delta_x

        # Calculate reward based on distance to center
        reward = self.calculate_reward(next_circle_x, circle_x)

        return next_circle_x, reward

    def calculate_reward(self, circle_x, prev_circle_x):
        """Calculate reward based on movement toward or away from center.
        Moving toward center = positive reward
        Moving away from center = negative reward

        Returns:
        - reward: scalar value
        """
        center_x = self.col_size // 2

        # Calculate distances to center for current and previous positions
        curr_distance = jnp.abs(circle_x - center_x)
        prev_distance = jnp.abs(prev_circle_x - center_x)

        closer_to_center = (prev_distance - curr_distance) > 0

        reward = jnp.where(
            closer_to_center,
            1.0 * self.reward_scale,
            -1.0 * self.reward_scale,
        )

        return reward

    def apply_lgn(self, video, prev_buffer):
        """Apply LGN model to a single frame with temporal buffer.

        Parameters:
        - frame: (row_size, col_size, 1)
        - prev_buffer: (lgn_buffer_length, row_size, col_size, 1)

        Returns:
        - lgn_output: (row_size, col_size, n_lgn_channels) LGN processed output
        - updated_buffer: updated buffer with new frame
        """
        vid_len = video.shape[0] if video is not None else 0
        if video is not None:
            # Roll buffer and add new frame
            buffer = jnp.roll(prev_buffer, shift=-vid_len, axis=0)
            buffer = buffer.at[-vid_len:].set(video)
        else:
            buffer = prev_buffer

        # Apply LGN processing
        spatial = self.lgn.spatial_response(buffer)
        firing_rates = self.lgn.firing_rates_from_spatial(*spatial)
        firing_rates = jnp.array(firing_rates)

        # Get output corresponding to the new video frames
        lgn_output = firing_rates[-vid_len:]

        # Convert to spike probability
        p_val = 1 - jnp.exp(-lgn_output / 1000.0)
        lgn_spike_input = p_val * 1.3

        return lgn_spike_input, buffer

    @jax.jit
    def empty_video_buffer(self, input_frame=None):
        """Create an empty video buffer with the specified length."""
        if input_frame is not None:
            return jnp.tile(input_frame[None, ...],
                            (self.lgn_buffer_length, 1, 1, 1))
        else:
            return jnp.zeros(
                (self.lgn_buffer_length, self.row_size, self.col_size, 1),
                dtype=jnp.float32,
            )

    def readout(self, state, spikes):
        """Use the historical spike counts to compute average firing rates for
        decision making.

        Parameters:
        - state: IBLRLTaskState
        - spikes: (T, n_neurons)

        Returns:
        - left_group_rate, right_group_rate, all_out_rate
        """
        # Average the valid entries in the decision buffer
        buffer_sum = jnp.sum(state.decision_buffer, axis=0)
        count = jnp.maximum(state.decision_buffer_count, 1)

        mean_decision = buffer_sum / count

        return (mean_decision[0], mean_decision[1], mean_decision[2])

    def reshape_spikes_for_decision(self, spike):
        """Reshape spike to get mean firing rate for decision making.

        Parameters:
        - spike: (n_neurons)

        Returns:
        - mean_rate: (n_neurons,) mean firing rate of layer 5 excitatory neuron
        over the time window
        """
        l5exc_left_output = spike[self.output_group1_indices]
        l5exc_right_output = spike[self.output_group2_indices]
        l5exc_all_output = spike[self.out_indices]

        return (
            jnp.mean(l5exc_left_output, axis=0),
            jnp.mean(l5exc_right_output, axis=0),
            jnp.mean(l5exc_all_output, axis=0),
        )

    def decode_action(self, l5exc_output, threshold=0.5):
        """Decode a binary action from network output.

        Parameters:
        - l5exc_output: (n_output_neurons,) mean firing rates of layer 5
        excitatory neurons
        - threshold: decision threshold

        Returns:
        - action: 0 (left) or 1 (right)
        """
        left_rate, right_rate, all_out_rate = l5exc_output

        action = jnp.where(
            self.use_left_right_decode,
            # Binary decision based on left and right group rates
            (left_rate < (right_rate * threshold)).astype(jnp.int16),
            # Alternative decision based on overall output rate
            (all_out_rate > threshold).astype(jnp.int16),
        )

        return action

    def init_modulator(self, pop_size, init_reward):
        # initialize the a modulator for each individual in the population
        modulator = RLModulator.empty(window_size=20, init_reward=init_reward)
        # Broadcast to population size
        modulator = jax.tree.map(
            lambda x: (jnp.broadcast_to(x, (pop_size, *x.shape))
                       if isinstance(x, jax.Array) else x),
            modulator,
        )
        return modulator
