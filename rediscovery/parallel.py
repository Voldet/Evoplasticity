"""Candidate-axis structure-of-arrays evaluation, partitioned over visible
devices.
"""
import jax
import numpy as np


class PopulationEvaluator:

    def __init__(self, function, in_axes, batch_size=None):
        self.devices = jax.local_devices()
        self.in_axes = in_axes
        self.batch_size = batch_size
        if batch_size is not None and batch_size < 1:
            raise ValueError('candidate batch size must be positive')
        self.compiled = [
            jax.jit(jax.vmap(function, in_axes=in_axes), device=d)
            for d in self.devices
        ]

    def __call__(self, *arguments):
        size = len(arguments[0])
        active = min(size, len(self.devices))
        per_device = (size + active - 1
                     ) // active if self.batch_size is None else self.batch_size
        output = []
        for start in range(0, size, active * per_device):
            pending = []
            for i in range(active):
                lo = start + i * per_device
                if lo >= size:
                    break
                hi = min(lo + per_device, size)
                indices = np.minimum(np.arange(lo, lo + per_device), size - 1)
                args = [
                    jax.device_put(
                        np.asarray(a)[indices] if axis == 0 else a,
                        self.devices[i])
                    for a, axis in zip(arguments, self.in_axes)
                ]
                pending.append((hi - lo, self.compiled[i](*args)))
            # Device calls above are asynchronous: queue every shard before
            # gathering.
            for count, result in pending:
                output.append(
                    jax.tree.map(lambda x: np.asarray(x)[:count], result))
        return jax.tree.map(lambda *parts: np.concatenate(parts, axis=0),
                            *output)
