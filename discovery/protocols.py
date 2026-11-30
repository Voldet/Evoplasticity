"""Reference task protocols with compact, numerically equivalent LGN histories.
"""
from evox import dataclass
import h5py
import jax
import jax.numpy as jnp
import numpy as np

from discovery.source_tasks import IBLRLTaskDataset
from discovery.source_tasks import VCDGratingTaskDataset
from discovery.source_tasks import VCDNITaskDataset

DEFAULTS = dict(intensity=.8,
                difficulty_level=1,
                abs_tolerance=1.,
                angle_window=600,
                move_step_size=1,
                center_tolerance=55,
                optimal_step_num=5,
                pre_delay_steps=1,
                n_pre_stim_steps=2,
                additional_sti_gain=1.,
                video_length=50,
                decision_window_size=3)


class CompactVCD:

    def empty_video_buffer(self, length):
        return self.lgn.zero_history()

    def apply_lgn(self, video, prev_buffer=None):
        spatial = self.lgn.project(video[self.pre_delay, :, :, 0])
        history = self.lgn.zero_history(
        ) if prev_buffer is None else prev_buffer
        events, history = self.lgn._forward(spatial, history)
        return events if prev_buffer is None else (events, history)


@dataclass
class Grating(CompactVCD, VCDGratingTaskDataset):
    pass


@dataclass
class NaturalImage(CompactVCD, VCDNITaskDataset):
    pass


@dataclass
class IBL(IBLRLTaskDataset):
    spatial_gallery: object = None

    def empty_video_buffer(self, input_frame=None):
        return self.lgn.zero_history()

    def generate_video(self, key, circle_x, action, is_new_trial):
        # Source dynamics=False: every frame shows the same final position.
        delta = jnp.where(
            is_new_trial, 0,
            jnp.where(action == 0, -self.move_step_size, self.move_step_size))
        position = jnp.rint(circle_x + delta).astype(jnp.int32)
        return self.spatial_gallery[position]

    def apply_lgn(self, spatial, prev_buffer):
        return self.lgn._forward_ibl(spatial, prev_buffer)


def make_task(name, network, visual, targets, natural_path, configuration=None):
    config = dict(DEFAULTS, **(configuration or {}))
    groups = dict(out_indices=jnp.asarray(
        np.sort(np.concatenate((network['group_a'], network['group_b'])))),
                  output_group1_indices=jnp.asarray(network['group_a']),
                  output_group2_indices=jnp.asarray(network['group_b']),
                  network_size=network['n_neurons'],
                  target_firing_rate=targets,
                  use_left_right_decode=True,
                  lgn=visual)
    if name == 'ibl':
        keys = ('move_step_size', 'center_tolerance', 'optimal_step_num',
                'pre_delay_steps', 'n_pre_stim_steps', 'additional_sti_gain',
                'video_length', 'decision_window_size')
        task = IBL(**groups, **{key: config[key] for key in keys})
        # Cache only the projection of images from the unchanged source
        # generator.
        key = jax.random.PRNGKey(0)
        frames = [
            np.asarray(task.generate_frame(key, jnp.array(float(x))))[:, :, 0]
            for x in range(241)
        ]
        gallery = visual.spatial(frames)
        return task.replace(spatial_gallery=gallery)
    layers = jnp.asarray(
        np.array([0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4,
                  4])[network['cell_classes']])
    groups['layerwise_node_type'] = layers
    if name == 'grating':
        return Grating(**groups,
                       abs_tolerance=config['abs_tolerance'],
                       angle_window=config['angle_window'])
    with h5py.File(natural_path) as handle:
        images = np.asarray(handle['data'])
    if images.ndim != 3 or images.shape[1:] != (120, 240):
        raise ValueError(
            ('The source natural-image protocol requires grayscale '
             'images of shape (120,240)'))
    return NaturalImage(**groups,
                        natural_img=jnp.asarray(images),
                        intensity=config['intensity'],
                        difficulty_level=config['difficulty_level'])
