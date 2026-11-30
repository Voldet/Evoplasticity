"""Fixed spatial and temporal LGN filters from the reference model."""

import argparse
import os
from pathlib import Path
import pickle as pkl
# import tqdm
import socket

from bmtk.simulator.filternet.lgnmodel.fitfuns import makeBasis_StimKernel
from bmtk.simulator.filternet.lgnmodel.spatialfilter import (
    GaussianSpatialFilter)
from bmtk.simulator.filternet.lgnmodel.temporalfilter import (
    TemporalFilterCosineBump)
from bmtk.simulator.filternet.lgnmodel.util_fns import (
    get_data_metrics_for_each_subclass)
from bmtk.simulator.filternet.lgnmodel.util_fns import (
    get_tcross_from_temporal_kernel)
import jax
from jax import lax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rediscovery import paths as path_config


def create_temporal_filter(inp_dict):
    opt_wts = inp_dict['opt_wts']
    opt_kpeaks = inp_dict['opt_kpeaks']
    opt_delays = inp_dict['opt_delays']
    # Use a cosine bump temporal filter
    temporal_filter = TemporalFilterCosineBump(opt_wts, opt_kpeaks, opt_delays)

    return temporal_filter


def create_one_unit_of_two_subunit_filter(prs, ttp_exp):
    filt = create_temporal_filter(prs)
    tcross_ind = get_tcross_from_temporal_kernel(
        filt.get_kernel(threshold=-1.0).kernel)
    filt_sum = filt.get_kernel(threshold=-1.0).kernel[:tcross_ind].sum()

    # Calculate delay offset needed to match response latency with data and
    # rebuild temporal filter
    del_offset = ttp_exp - tcross_ind
    if del_offset >= 0:
        delays = prs['opt_delays']
        delays[0] = delays[0] + del_offset
        delays[1] = delays[1] + del_offset
        prs['opt_delays'] = delays
        filt_new = create_temporal_filter(prs)
    else:
        print('del_offset < 0')

    return filt_new, filt_sum


def temporal_filter(all_spatial_responses, temporal_kernels):
    """Apply temporal filtering using depthwise convolution in JAX.
    all_spatial_responses: [time, neurons]
    temporal_kernels: [neurons, kernel_length]
    """
    # Prepare input: [N, H, W, C] -> [1, time + pad, 1, neurons]
    kernel_len = temporal_kernels.shape[-1]
    pad = [(0, 0), (kernel_len - 1, 0), (0, 0), (0, 0)]
    tr_spatial_responses = jnp.pad(all_spatial_responses[None, :, None, :], pad)

    # Reshape kernels: [neurons, kernel_length] -> [kernel_length, 1, neurons,
    # 1]
    tr_temporal_kernels = jnp.transpose(
        temporal_kernels)  # [kernel_length, neurons]
    tr_temporal_kernels = tr_temporal_kernels[:, None, None, :]

    # Depthwise convolution
    filtered_output = lax.conv_general_dilated(
        lhs=tr_spatial_responses,
        rhs=tr_temporal_kernels,
        window_strides=(1, 1),
        padding='VALID',
        dimension_numbers=('NHWC', 'HWIO', 'NHWC'),
        feature_group_count=tr_spatial_responses.shape[-1],  # depthwise
        precision=lax.Precision.HIGHEST,
    )

    return filtered_output[0, :, 0]  # Shape: [time, neurons]


def transfer_function(_a):
    """Keep only values greater than 0"""
    return jnp.where(_a >= 0, _a, 0.0)


def select_spatial(x, y, convolved_movie):
    """Select spatial responses: Select the corresponding responses based on the
    values of x and y
    """
    i1 = jnp.stack((np.floor(y), np.floor(x)), -1).astype(jnp.int32)
    i2 = jnp.stack((np.ceil(y), np.floor(x)), -1).astype(jnp.int32)
    i3 = jnp.stack((np.floor(y), np.ceil(x)), -1).astype(jnp.int32)
    i4 = jnp.stack((np.ceil(y), np.ceil(x)), -1).astype(jnp.int32)

    assert convolved_movie.ndim == 3, (
        'convolved_movie must have shape (frames, height, width)')
    assert x.shape == y.shape, "x and y must have the same shape"
    assert x.ndim == 1, "x and y must be 1D arrays"

    # convolved_movie shape: (frames, height, width)
    # We want to index into (height, width, frames)
    transposed_convolved_movie = jnp.transpose(convolved_movie, (1, 2, 0))

    sr1 = transposed_convolved_movie[i1[:, 0], i1[:, 1]]
    sr2 = transposed_convolved_movie[i2[:, 0], i2[:, 1]]
    sr3 = transposed_convolved_movie[i3[:, 0], i3[:, 1]]
    sr4 = transposed_convolved_movie[i4[:, 0], i4[:, 1]]

    ss = jnp.stack((sr1, sr2, sr3, sr4), 0)
    y_factor = (y - jnp.floor(y))
    x_factor = (x - jnp.floor(x))
    weights = jnp.array([(1 - x_factor) * (1 - y_factor),
                         (1 - x_factor) * y_factor, x_factor * (1 - y_factor),
                         x_factor * y_factor])
    # ss: (4, N, frames), weights: (4, N)
    spatial_responses = jnp.sum(ss * weights[..., None], axis=0)
    spatial_responses = spatial_responses.T  # shape: (frames, N)
    return spatial_responses


class LGN(object):
    """LGN (Lateral Geniculate Nucleus) model class

    This class implements the functionality of LGN, including data loading,
    creation and application of spatial and temporal filters,
    and computation of neuron firing rates.
    """

    def __init__(self, lgn_data_path=None, cache_dir=None, paths_config=None):
        """Initialize the reference filters and their configured cache.

        Args:
            lgn_data_path: LGN CSV file, or None to use paths.json.
            cache_dir: Cache directory, or None for a configured, CSV-keyed
                cache.
            paths_config: Optional JSON file used to resolve default resources.
        """
        paths = path_config.load_paths(paths_config)
        path = lgn_data_path if lgn_data_path is not None else paths['lgn_csv']
        if cache_dir is None:
            cache_dir = path_config.lgn_cache_dir(path, paths['lgn_cache'])

        d = pd.read_csv(path, delimiter=' ')
        # print(d['spatial_size'])
        spatial_sizes = d['spatial_size'].to_numpy()
        self.spatial_sizes = spatial_sizes
        model_id = d['model_id'].to_numpy()
        self.model_id = model_id

        # Set the amplitude of the neurons (1 for ON, -1 for OFF)
        amplitude = np.array(
            [1. if a.count('ON') > 0 else -1. for a in model_id])
        non_dom_amplitude = np.zeros_like(amplitude)

        # Check if it is a composite neuron (both ON and OFF)
        is_composite = np.array([
            a.count('ON') > 0 and a.count('OFF') > 0 for a in model_id
        ]).astype(np.float32)
        self.is_composite = is_composite

        # Extract the spatial positions of the neurons
        x = d['x'].to_numpy()
        y = d['y'].to_numpy()
        non_dominant_x = np.zeros_like(x)
        non_dominant_y = np.zeros_like(y)
        tuning_angle = d['tuning_angle'].to_numpy()
        subfield_separation = d['sf_sep'].to_numpy()

        # Compute or load the spontaneous firing rates
        root_path = os.fspath(cache_dir)
        os.makedirs(root_path, exist_ok=True)
        s_path = os.path.join(root_path, 'spontaneous_firing_rates.pkl')
        if not os.path.exists(s_path):
            cell_type = [a[:a.find('_')] for a in model_id]
            tf_str = [a[a.find('_') + 1:] for a in model_id]
            spontaneous_firing_rates = []
            print('Computing spontaneous firing rates')
            # for a, b in tqdm.tqdm(zip(cell_type, tf_str),
            # total=len(model_id)):
            for a, b in zip(cell_type, tf_str):
                if a.count('ON') > 0 and a.count('OFF') > 0:
                    spontaneous_firing_rates.append(-1)
                else:
                    spontaneous_firing_rate = get_data_metrics_for_each_subclass(
                        a)[b]['spont_exp']
                    spontaneous_firing_rates.append(spontaneous_firing_rate[0])
            spontaneous_firing_rates = np.array(spontaneous_firing_rates)
            with open(s_path, 'wb') as f:
                pkl.dump(spontaneous_firing_rates, f)
                print('Caching spontaneous firing rates')
        else:
            with open(s_path, 'rb') as f:
                spontaneous_firing_rates = pkl.load(f)

        # Extract temporal kernel parameters
        temporal_peaks_dom = np.stack(
            (d['kpeaks_dom_0'].to_numpy(), d['kpeaks_dom_1'].to_numpy()), -1)
        temporal_weights = np.stack(
            (d['weight_dom_0'].to_numpy(), d['weight_dom_1'].to_numpy()), -1)
        temporal_delays = np.stack(
            (d['delay_dom_0'].to_numpy(), d['delay_dom_1'].to_numpy()), -1)

        temporal_peaks_non_dom = np.stack((d['kpeaks_non_dom_0'].to_numpy(),
                                           d['kpeaks_non_dom_1'].to_numpy()),
                                          -1)
        temporal_weights_non_dom = np.stack((d['weight_non_dom_0'].to_numpy(),
                                             d['weight_non_dom_1'].to_numpy()),
                                            -1)
        temporal_delays_non_dom = np.stack(
            (d['delay_non_dom_0'].to_numpy(), d['delay_non_dom_1'].to_numpy()),
            -1)

        # Compute or load the temporal kernels
        # values from bmtk
        t_path = os.path.join(root_path, 'temporal_kernels.pkl')
        kernel_length = 700
        if not os.path.exists(t_path):
            nkt = 600
            dom_temporal_kernels = []
            non_dom_temporal_kernels = []
            print('Computing temporal kernels')
            # for i in tqdm.tqdm(range(x.shape[0])):
            for i in range(x.shape[0]):
                dom_temporal_kernel = np.zeros((kernel_length,), np.float32)
                non_dom_temporal_kernel = np.zeros((kernel_length,), np.float32)
                if model_id[i].count('ON') > 0 and model_id[i].count('OFF') > 0:
                    non_dom_params = dict(opt_wts=temporal_weights_non_dom[i],
                                          opt_kpeaks=temporal_peaks_non_dom[i],
                                          opt_delays=temporal_delays_non_dom[i])
                    dom_params = dict(opt_wts=temporal_weights[i],
                                      opt_kpeaks=temporal_peaks_dom[i],
                                      opt_delays=temporal_delays[i])
                    # set the non-dominant subunit amplitude to unity
                    amp_on = 1.0

                    if model_id[i].count('sONsOFF_001') > 0:
                        (non_dom_filter,
                         non_dom_sum) = create_one_unit_of_two_subunit_filter(
                             non_dom_params, 121.)
                        (dom_filter,
                         dom_sum) = create_one_unit_of_two_subunit_filter(
                             dom_params, 115.)

                        spont = 4.0
                        max_roff = 35.0
                        max_ron = 21.0
                        amp_off = -(max_roff / max_ron) * (
                            non_dom_sum / dom_sum) * amp_on - (
                                spont *
                                (max_roff - max_ron)) / (max_ron * dom_sum)
                    elif model_id[i].count('sONtOFF_001') > 0:
                        (non_dom_filter,
                         non_dom_sum) = create_one_unit_of_two_subunit_filter(
                             non_dom_params, 93.5)
                        (dom_filter,
                         dom_sum) = create_one_unit_of_two_subunit_filter(
                             dom_params, 64.8)

                        spont = 5.5
                        max_roff = 46.0
                        max_ron = 31.0
                        amp_off = -0.7 * (max_roff / max_ron) * (
                            non_dom_sum / dom_sum) * amp_on - (
                                spont *
                                (max_roff - max_ron)) / (max_ron * dom_sum)
                    else:
                        raise ValueError('Unknown cell type')
                    non_dom_amplitude[i] = amp_on
                    amplitude[i] = amp_off
                    spontaneous_firing_rates[i] = spont / 2

                    hor_offset = np.cos(tuning_angle[i] * np.pi /
                                        180.) * subfield_separation[i] + x[i]
                    vert_offset = np.sin(tuning_angle[i] * np.pi /
                                         180.) * subfield_separation[i] + y[i]
                    non_dominant_x[i] = hor_offset
                    non_dominant_y[i] = vert_offset
                    dom_temporal_kernel[-len(dom_filter.kernel_data
                                            ):] = dom_filter.kernel_data[::-1]
                    non_dom_temporal_kernel[
                        -len(non_dom_filter.kernel_data
                            ):] = non_dom_filter.kernel_data[::-1]
                else:
                    dd = dict(neye=0,
                              ncos=2,
                              kpeaks=temporal_peaks_dom[i],
                              b=.3,
                              delays=[temporal_delays[i].astype(np.int32)])
                    kernel_data = np.dot(makeBasis_StimKernel(dd, nkt),
                                         temporal_weights[i])
                    dom_temporal_kernel[-len(kernel_data):] = kernel_data

                dom_temporal_kernels.append(dom_temporal_kernel)
                non_dom_temporal_kernels.append(non_dom_temporal_kernel)
            dom_temporal_kernels = np.array(dom_temporal_kernels).astype(
                np.float32)
            non_dom_temporal_kernels = np.array(
                non_dom_temporal_kernels).astype(np.float32)
            to_save = dict(dom_temporal_kernels=dom_temporal_kernels,
                           non_dom_temporal_kernels=non_dom_temporal_kernels,
                           non_dominant_x=non_dominant_x,
                           non_dominant_y=non_dominant_y,
                           amplitude=amplitude,
                           non_dom_amplitude=non_dom_amplitude,
                           spontaneous_firing_rates=spontaneous_firing_rates)
            with open(t_path, 'wb') as f:
                pkl.dump(to_save, f)
                print('Caching temporal kernels...')
        else:
            with open(t_path, 'rb') as f:
                loaded = pkl.load(f)
            dom_temporal_kernels = loaded['dom_temporal_kernels']
            non_dom_temporal_kernels = loaded['non_dom_temporal_kernels']
            non_dominant_x = loaded['non_dominant_x']
            non_dominant_y = loaded['non_dominant_y']
            amplitude = loaded['amplitude']
            non_dom_amplitude = loaded['non_dom_amplitude']
            spontaneous_firing_rates = loaded['spontaneous_firing_rates']
        truncation = np.min(
            np.sum(np.cumsum(np.abs(dom_temporal_kernels), axis=1) <= 1e-6, 1))
        non_dom_truncation = np.min(
            np.sum(
                np.cumsum(np.abs(non_dom_temporal_kernels), axis=1) <= 1e-6, 1))
        truncation = np.min([truncation, non_dom_truncation])
        # print(f'Could truncate {truncation} steps from filter')

        x = x * 239 / 240
        y = y * 119 / 120
        x[np.floor(x) < 0] = 0.
        y[np.floor(y) < 0] = 0.

        non_dominant_x = non_dominant_x * 239 / 240
        non_dominant_y = non_dominant_y * 119 / 120
        non_dominant_x[np.floor(non_dominant_x) < 0] = 0.
        non_dominant_y[np.floor(non_dominant_y) < 0] = 0.
        non_dominant_x[np.ceil(non_dominant_x) >= 239.] = 239.
        non_dominant_y[np.ceil(non_dominant_y) >= 119.] = 119.

        self.x = x
        self.y = y
        self.non_dominant_x = non_dominant_x
        self.non_dominant_y = non_dominant_y
        self.amplitude = amplitude
        self.non_dom_amplitude = non_dom_amplitude
        self.spontaneous_firing_rates = spontaneous_firing_rates
        self.dom_temporal_kernels = dom_temporal_kernels
        self.non_dom_temporal_kernels = non_dom_temporal_kernels

    def spatial_response(self, movie):
        """Compute the spatial response for a given movie

        Args:
        movie (numpy.ndarray): Input movie data

        Returns:
        tuple: Tuple containing dominant and non-dominant spatial responses
        """

        # Set the spatial sampling interval and define the spatial range for
        # grouping receptive fields of different sizes
        d_spatial = 1.
        spatial_range = np.arange(0, 15, d_spatial)

        # Neuron spatial position and size information
        x = self.x
        y = self.y
        non_dominant_x = self.non_dominant_x
        non_dominant_y = self.non_dominant_y
        spatial_sizes = self.spatial_sizes

        # Define the spatial filter
        x_range = np.arange(-50, 51)
        y_range = np.arange(-50, 51)

        all_spatial_responses = []
        neuron_ids = []

        all_non_dom_spatial_responses = []

        # Loop over the spatial range
        for i in range(len(spatial_range) - 1):
            # Select neurons within the current spatial range
            sel = np.logical_and(spatial_sizes < spatial_range[i + 1],
                                 spatial_sizes >= spatial_range[i])
            if np.sum(sel) <= 0:
                continue
            neuron_ids.extend(np.where(sel)[0])

            # construct spatial filter
            sigma = np.round(np.mean(spatial_range[i:i + 2])) / 3.
            original_filter = GaussianSpatialFilter(translate=(0., 0.),
                                                    sigma=(sigma, sigma),
                                                    origin=(0., 0.))
            kernel = original_filter.get_kernel(x_range, y_range,
                                                amplitude=1.).full()

            # Trim the gaussian filter, keeping only the non-zero parts
            nonzero_inds = np.where(np.abs(kernel) > 1e-9)
            rm, rM = nonzero_inds[0].min(), nonzero_inds[0].max()
            cm, cM = nonzero_inds[1].min(), nonzero_inds[1].max()
            kernel = kernel[rm:rM + 1, cm:cM + 1]
            gaussian_filter = kernel[..., None, None]
            gaussian_filter = jnp.array(gaussian_filter)

            # gaussian_filter =
            # create_gaussian_filter(np.round(np.mean(spatial_range[i:i+2])))
            # Apply the spatial filter to the movie
            convolved_movie = lax.conv_general_dilated(
                lhs=movie,  # input
                rhs=gaussian_filter,  # filter
                window_strides=(1, 1),
                padding='SAME',
                dimension_numbers=('NHWC', 'HWIO', 'NHWC'),
                precision=lax.Precision.HIGHEST,
            )[..., 0]
            convolved_movie = jax.block_until_ready(convolved_movie)

            # Select spatial responses for neurons within the current spatial
            # range
            spatial_responses = select_spatial(x[sel], y[sel], convolved_movie)
            non_dom_spatial_responses = select_spatial(non_dominant_x[sel],
                                                       non_dominant_y[sel],
                                                       convolved_movie)
            all_spatial_responses.append(spatial_responses)
            all_non_dom_spatial_responses.append(non_dom_spatial_responses)
        neuron_ids = jnp.array(neuron_ids)

        # Concatenate all spatial responses along axis 1
        all_spatial_responses = jnp.concatenate(all_spatial_responses, axis=1)
        all_non_dom_spatial_responses = jnp.concatenate(
            all_non_dom_spatial_responses, axis=1)

        # Sort the responses based on neuron IDs
        sorted_neuron_ids_indices = jnp.argsort(neuron_ids)
        all_spatial_responses = all_spatial_responses[:,
                                                      sorted_neuron_ids_indices]
        all_non_dom_spatial_responses = all_non_dom_spatial_responses[:,
                                                                      sorted_neuron_ids_indices]

        # print(f'Dominant spatial reponses computed:
        # {all_spatial_responses.shape}')
        # print(f'Non dominant spatial reponses computed:
        # {all_non_dom_spatial_responses.shape}')

        return all_spatial_responses, all_non_dom_spatial_responses

    def firing_rates_from_spatial(self, all_spatial_responses,
                                  all_non_dom_spatial_responses):
        """Compute firing rates from spatial responses

        Args:
        all_spatial_responses (numpy.ndarray): All dominant spatial responses
        all_non_dom_spatial_responses (numpy.ndarray): All non-dominant spatial
        responses

        Returns:
        numpy.ndarray: Computed firing rates
        """

        # Apply temporal filtering
        dom_filtered_output = temporal_filter(all_spatial_responses,
                                              self.dom_temporal_kernels)
        non_dom_filtered_output = temporal_filter(all_non_dom_spatial_responses,
                                                  self.non_dom_temporal_kernels)

        # Compute firing rates
        # combined_filtered_output = dom_filtered_output * amplitude +
        # non_dom_filtered_output * non_dom_amplitude
        firing_rates = transfer_function(dom_filtered_output * self.amplitude +
                                         self.spontaneous_firing_rates)
        multi_firing_rates = firing_rates + transfer_function(
            non_dom_filtered_output * self.non_dom_amplitude +
            self.spontaneous_firing_rates)
        firing_rates = firing_rates * (
            1 - self.is_composite) + multi_firing_rates * self.is_composite
        return firing_rates


def main():
    """Plot LGN responses to the NumPy movie configured in paths.json."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument('--paths-config', type=Path)
    args = parser.parse_args()
    paths = path_config.load_paths(args.paths_config)
    movie = np.load(paths['lgn_demo_movie'])

    lgn = LGN(paths_config=args.paths_config)
    spatial = lgn.spatial_response(movie)
    firing_rates = lgn.firing_rates_from_spatial(*spatial)

    # fig, ax = plt.subplots(figsize=(12, 12))
    fig = plt.figure(figsize=(12, 12))
    gs = fig.add_gridspec(5, 1)
    ax = fig.add_subplot(gs[:4])
    if False:
        import h5py
        f = h5py.File(paths['lgn_reference_activity'], mode='r')
        d = np.array(f['firing_rates_Hz'])
        data = firing_rates[:, :4000].T - d[:4000]
        abs_max = np.abs(data).max()
        p = ax.pcolormesh(data, cmap='seismic', vmin=-abs_max, vmax=abs_max)
    else:
        data = firing_rates.T
        p = ax.pcolormesh(data, cmap='cividis')
    plt.colorbar(p, ax=ax)
    ax = fig.add_subplot(gs[4])
    ax.plot(data.mean(0))
    paths['lgn_demo_plot'].parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(paths['lgn_demo_plot'], dpi=300)
    plt.show()
