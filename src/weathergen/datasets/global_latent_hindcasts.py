# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Latents of a global model, read straight from its hindcast runs.

A hindcast root holds one directory per inference run, ``<root>/<year>/lat<YYYYMMDD>t<HHMM><tag>/``,
with ``validation_chkpt*_rank*.zip`` files and a ``MANIFEST.json`` that lists each zip's byte size
and inits. Each zip is a zarr group with one sample per init, in the MANIFEST's order. Sample ``s``
holds ``latent/<k>/prediction/data`` [n_tokens, dim, 1] for the leads k = 0 .. n_leads - 1: state k
of init b covers [b + k * step, b + (k + 1) * step), k = 0 is the encoded input window. Tokens are
nested HEALPix ids at the global level in the tokenizer convention (phi = lon + 180), i.e. the same
ids as ``NativeGrid.active_to_global``.

Only the global tokens under the regional forecast grid are read.

``global_halo.mode`` selects how a run uses the latents:

- ``forecast`` (default): the regional encoders fill the footprint, the global latents fill the
  halo before every forecast-engine step (model/global_halo.py).
- ``onlydecode``: no encoder, fusion, halo mapping or forecast engine. The forecast grid is at the
  hindcasts' own level (fe_healpix_level == global level), and output step s decodes lead
  ``s * ratio`` as is, i.e. the global state valid at the step's target window.
"""

import glob
import json
import os
import pathlib

import numpy as np
import zarr
from numpy.typing import NDArray

GLOBAL_LATENT_MODES = ("forecast", "onlydecode")


def global_latents_mode(cf) -> str | None:
    """Mode of ``cf.global_halo`` (None if absent)."""
    cfg = cf.get("global_halo")
    if cfg is None:
        return None
    mode = cfg.get("mode", "forecast")
    assert mode in GLOBAL_LATENT_MODES, f"global_halo.mode {mode} not in {GLOBAL_LATENT_MODES}"
    return mode


def global_cell_ids(active_to_global, level: int, level_global: int) -> NDArray:
    """Sorted ancestors at ``level_global`` of a grid's cells: the global tokens it reads."""
    shift = 2 * (level - level_global)
    assert shift >= 0, f"global level {level_global} is finer than the forecast level {level}"
    return np.unique(np.asarray(active_to_global, dtype=np.int64) >> shift)


def complete_zips(run_dir: pathlib.Path) -> list[tuple[str, list[str]]]:
    """(zip path, inits) of a run whose zips are all present with the MANIFEST's byte sizes."""
    # runs still being copied may be unreadable (mode 700) or incomplete
    try:
        manifest = json.loads((run_dir / "MANIFEST.json").read_text())
        zips = {n: f for n, f in manifest.get("files", {}).items() if n.endswith(".zip")}
        if not zips or any((run_dir / n).stat().st_size != f["bytes"] for n, f in zips.items()):
            return []
    except (OSError, json.JSONDecodeError):
        return []
    inits = manifest.get("inits", {})
    return [(str(run_dir / name), list(inits.get(name, []))) for name in sorted(zips)]


def _seconds(times) -> NDArray:
    return np.asarray(times, dtype="datetime64[s]").astype(np.int64)


class GlobalLatentHindcasts:
    """Read-only access to the hindcast runs under ``roots``, cropped to a forecast grid.

    Only runs whose zips are complete are used. Where several roots hold the same init, the first
    one wins; within a root, the run filed under the init's own year (a year's runs share one input
    configuration, and Jan 1 can also sit at the end of the previous year). Nothing stays open
    between calls, so an instance created in the sampler can be used from the data loader workers.
    """

    def __init__(self, roots, active_to_global, level: int) -> None:
        self.roots = [str(roots)] if isinstance(roots, str | os.PathLike) else list(map(str, roots))
        best: dict[int, tuple[tuple[int, bool], str, int]] = {}
        for i_root, root in enumerate(self.roots):
            for run_dir in sorted(glob.glob(os.path.join(root, "*", "lat*"))):
                year = pathlib.Path(run_dir).parent.name
                for zip_path, inits in complete_zips(pathlib.Path(run_dir)):
                    for pos, init in enumerate(np.asarray(inits, dtype="datetime64[s]")):
                        rank = (i_root, str(init.astype("datetime64[Y]")) != year)
                        key = int(init.astype(np.int64))
                        if key not in best or rank < best[key][0]:
                            best[key] = (rank, zip_path, pos)
        # init (s since epoch) -> (zip, sample)
        self._index = {key: (zip_path, pos) for key, (_, zip_path, pos) in best.items()}
        assert self._index, f"no complete hindcast runs under {self.roots}"
        self._inits = np.array(sorted(self._index), dtype=np.int64)

        # layout, from the first init
        zip_path, pos = self._index[int(self._inits[0])]
        zs = zarr.storage.ZipStore(zip_path, mode="r")
        sample = zarr.open_group(zs, mode="r")[str(pos)]
        interval = sample["latent/0/prediction"].attrs["source_interval"]
        self.step = np.datetime64(interval["end"], "s") - np.datetime64(interval["start"], "s")
        self.num_leads = len(list(sample["latent"].group_keys()))
        num_tokens, self.dim = sample["latent/0/prediction/data"].shape[:2]
        zs.close()
        self.level = int(round(np.log(num_tokens / 12) / np.log(4)))
        assert 12 * 4**self.level == num_tokens, f"{num_tokens} tokens are not a HEALPix level"

        self.cell_ids = global_cell_ids(active_to_global, level, self.level)
        self.num_cells = self.cell_ids.size

    @property
    def num_available(self) -> int:
        return self._inits.size

    def is_available(self, times) -> NDArray:
        return np.isin(_seconds(times), self._inits)

    def get(self, init_time, leads) -> NDArray:
        """Latents of one init at the given leads: float32 [len(leads), n_cells, dim]."""
        init = np.datetime64(init_time, "s")
        entry = self._index.get(int(_seconds(init)))
        assert entry is not None, f"no global latents for init {init}"
        leads = np.asarray(leads, dtype=np.int64)
        assert leads.min() >= 0 and leads.max() < self.num_leads, f"leads {leads} out of range"
        zip_path, pos = entry
        zs = zarr.storage.ZipStore(zip_path, mode="r")
        try:
            sample = zarr.open_group(zs, mode="r")[str(pos)]
            start = sample["latent/0/prediction"].attrs["source_interval"]["start"]
            assert np.datetime64(start, "s") == init, f"{zip_path} sample {pos} is init {start}"
            cells = (self.cell_ids, slice(None), 0)
            data = np.stack(
                [
                    sample[f"latent/{k}/prediction/data"].get_orthogonal_selection(cells)
                    for k in leads
                ]
            )
        finally:
            zs.close()
        assert np.isfinite(data).all(), f"non-finite global latents in {zip_path} sample {pos}"
        return data.astype(np.float32, copy=False)
