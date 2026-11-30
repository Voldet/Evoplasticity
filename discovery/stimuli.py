"""180-ms behavioral stimuli, compact spatial LGN features and exact FIR
history.
"""
import jax
import jax.numpy as jnp
import numpy as np

TRIAL_MS = 180
STIMULUS = slice(30, 90)
RESPONSE = slice(90, 120)


def piecewise_fir_coefficients(kernels,
                               trial_ms=TRIAL_MS,
                               start=STIMULUS.start,
                               stop=STIMULUS.stop,
                               buffer_length=600):
    """Integrate source temporal kernels over the frames in its finite buffer.
    """
    kernel_length = kernels.shape[-1]
    n_frames = (buffer_length - trial_ms + stop - 1) // trial_ms + 1
    t = np.arange(trial_ms)[None, :]
    lag = np.arange(n_frames)[:, None] * trial_ms + t
    lo = np.clip(lag - (stop - 1), 0, kernel_length)
    hi = np.clip(lag - start + 1, 0, kernel_length)
    prefix = np.concatenate((np.zeros(
        (len(kernels), 1)), np.cumsum(
            kernels[:, ::-1], axis=1, dtype=np.float64)),
                            axis=1)
    return (prefix[:, hi] - prefix[:, lo]).transpose(1, 2, 0).astype(np.float32)


class VisualInput:

    def __init__(self, csv_path, cache_dir):
        from discovery.lgn import LGN
        self.lgn = LGN(str(csv_path), cache_dir)
        self.lgn.dom_temporal_kernels = jnp.asarray(
            self.lgn.dom_temporal_kernels)
        self.lgn.non_dom_temporal_kernels = jnp.asarray(
            self.lgn.non_dom_temporal_kernels)
        self.n_lgn, self.kernel_length = self.lgn.dom_temporal_kernels.shape
        self.fir_coefficients = jnp.stack([
            jnp.asarray(piecewise_fir_coefficients(np.asarray(k)))
            for k in (self.lgn.dom_temporal_kernels,
                      self.lgn.non_dom_temporal_kernels)
        ])
        self.ibl_fir_coefficients = jnp.stack([
            jnp.asarray(
                piecewise_fir_coefficients(np.asarray(k), 50, 0, 50, 150))
            for k in (self.lgn.dom_temporal_kernels,
                      self.lgn.non_dom_temporal_kernels)
        ])
        self._spatial_cache = {}
        self.forward = jax.jit(self._forward)
        self.project = jax.jit(self._project)

    def spatial(self, frames):
        result = []
        for frame in frames:
            key = frame.tobytes()
            if key not in self._spatial_cache:
                self._spatial_cache[key] = self.project(jnp.asarray(frame))
            result.append(self._spatial_cache[key])
        return jnp.stack(result)

    def _project(self, frame):
        spatial = self.lgn.spatial_response(frame[None, :, :, None])
        return jnp.stack([s[0] for s in spatial])

    def zero_history(self):
        return jnp.zeros((2, self.fir_coefficients.shape[1] - 1, self.n_lgn),
                         dtype=jnp.float32)

    def _forward(self, spatial, history):
        return self._filter(spatial, history, self.fir_coefficients)

    def _forward_ibl(self, spatial, history):
        return self._filter(spatial, history, self.ibl_fir_coefficients)

    def _filter(self, spatial, history, coefficients):
        responses = jnp.concatenate((spatial[:, None, :], history), axis=1)
        filtered = jnp.einsum('sptn,spn->stn', coefficients, responses)
        dom, non_dom = filtered[0], filtered[1]
        primary = jax.nn.relu(dom * self.lgn.amplitude +
                              self.lgn.spontaneous_firing_rates)
        secondary = jax.nn.relu(non_dom * self.lgn.non_dom_amplitude +
                                self.lgn.spontaneous_firing_rates)
        composite = self.lgn.is_composite
        rates = primary * (1 - composite) + (primary + secondary) * composite
        # BaseVCDTaskDataset.apply_lgn and RLTaskDataset.apply_lgn in the
        # source.
        inputs = (1 - jnp.exp(-rates / 1000.)) * 1.3
        return inputs, responses[:, :-1]
