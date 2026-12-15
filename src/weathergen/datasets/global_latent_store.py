# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Precomputed latents of a global model, cropped to the regional forecast grid.

The store is a zarr v3 directory indexed by init time: slot = (init - epoch) // step. Each slot
holds all leads of one global forecast:

- ``latents``    float16 [n_slots, n_leads, n_cells, dim]: global state k of init b covers
  [b + k * step, b + (k + 1) * step); k = 0 is the encoded input window.
- ``registers``  float16 [n_slots, n_leads, n_registers, dim]
- ``available``  bool [n_slots]
- ``cell_ids``   int64 [n_cells]: nested HEALPix ids at ``level`` in the tokenizer convention
  (phi = lon + 180), i.e. the same ids as ``NativeGrid.active_to_global``.
- ``chan_mean`` / ``chan_std`` float32 [dim]: per-channel statistics over the training slots.

Written by scripts/extract_global_latent_crop.py.
"""

import os

import numpy as np
import zarr
from numpy.typing import NDArray


def global_cell_ids(active_to_global, level: int, level_global: int) -> NDArray:
    """Sorted ancestors at ``level_global`` of a grid's cells: the cells a global store holds."""
    shift = 2 * (level - level_global)
    assert shift >= 0, f"global level {level_global} is finer than the forecast level {level}"
    return np.unique(np.asarray(active_to_global, dtype=np.int64) >> shift)


def slot_of(times, epoch: np.datetime64, step: np.timedelta64) -> NDArray:
    """Slot index of each init time; -1 where a time is not on the store's calendar."""
    times = np.asarray(times, dtype="datetime64[s]")
    delta = times - np.datetime64(epoch, "s")
    step = np.timedelta64(step, "s")
    slots = (delta // step).astype(np.int64)
    return np.where(delta % step == np.timedelta64(0, "s"), slots, -1)


class GlobalLatentStore:
    """Read-only access to a cropped global-latent store.

    The zarr group is opened lazily and re-opened after a fork, so one instance can be created in
    the sampler and used from the data loader workers.
    """

    def __init__(self, path: str) -> None:
        self.path = str(path)
        self._group = None
        self._pid = None

        group = self.group
        attrs = group.attrs
        self.epoch = np.datetime64(attrs["epoch"], "s")
        self.step = np.timedelta64(int(attrs["step_seconds"]), "s")
        self.level = int(attrs["level"])
        self.num_slots, self.num_leads, self.num_cells, self.dim = group["latents"].shape
        self.cell_ids = np.asarray(group["cell_ids"][:], dtype=np.int64)
        self.available = np.asarray(group["available"][:], dtype=bool)
        self.has_stats = "chan_mean" in group and "chan_std" in group
        if self.has_stats:
            self.chan_mean = np.asarray(group["chan_mean"][:], dtype=np.float32)
            self.chan_std = np.asarray(group["chan_std"][:], dtype=np.float32)

    @property
    def group(self):
        if self._group is None or self._pid != os.getpid():
            self._group = zarr.open_group(self.path, mode="r")
            self._pid = os.getpid()
        return self._group

    def slots(self, times) -> NDArray:
        """Slot index of each init time, -1 if off the calendar or outside the store."""
        slots = slot_of(times, self.epoch, self.step)
        return np.where((slots >= 0) & (slots < self.num_slots), slots, -1)

    def is_available(self, times) -> NDArray:
        slots = self.slots(times)
        return np.where(slots >= 0, self.available[np.clip(slots, 0, None)], False)

    def get(self, init_time, leads) -> NDArray:
        """Latents of one init at the given leads: float32 [len(leads), n_cells, dim]."""
        slot = int(self.slots([init_time])[0])
        assert slot >= 0 and self.available[slot], f"no global latents for init {init_time}"
        leads = np.asarray(leads, dtype=np.int64)
        assert leads.min() >= 0 and leads.max() < self.num_leads, f"leads {leads} out of range"
        # one chunk per slot: read the slot once, then pick the leads
        data = self.group["latents"][slot]
        return np.asarray(data[leads], dtype=np.float32)

    def normalize(self, latents: NDArray) -> NDArray:
        assert self.has_stats, f"{self.path} has no chan_mean/chan_std; run the --stats step"
        return (latents - self.chan_mean) / self.chan_std
