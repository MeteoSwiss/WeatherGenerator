# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Lateral boundaries for a regional forecast grid from the latents of a global model.

Before every forecast-engine step the halo tokens (forecast-grid cells outside the regional data
footprint) are replaced by global latents. The global latents live on a coarser HEALPix level:
each halo cell takes its ancestor's token. With one global state per step (e.g. the one at the
step's input time) the token is injected as is; several states (e.g. the ones before, at and after
the step's input time, concatenated along the channels) are mapped to the regional latent width by
an MLP.
"""

import numpy as np
import torch
from numpy.typing import NDArray

from weathergen.datasets.global_latent_hindcasts import global_cell_ids
from weathergen.model.layers import MLP


class GlobalHaloInjector(torch.nn.Module):
    """Overwrite the halo tokens of ``(B, num_aux + cells * Q, D)`` with global latents."""

    def __init__(
        self,
        grid,
        footprint: NDArray,
        level_global: int,
        dim_global: int,
        dim: int,
        num_aux: int = 0,
        num_queries: int = 1,
        num_states: int = 1,
        hidden_factor: float = 1,
    ) -> None:
        super().__init__()
        footprint = np.asarray(footprint, dtype=bool)
        assert footprint.shape == (grid.num_cells,), (footprint.shape, grid.num_cells)
        halo = np.flatnonzero(~footprint)
        assert halo.size > 0, "the forecast grid has no halo (fe_healpix_active_region rings 0?)"

        shift = 2 * (grid.level - level_global)
        self.cell_ids = global_cell_ids(grid.active_to_global, grid.level, level_global)
        ancestors = np.asarray(grid.active_to_global, dtype=np.int64)[halo] >> shift
        parent_pos = np.searchsorted(self.cell_ids, ancestors)

        # token positions of the halo cells (cell-major, query-minor after the aux tokens)
        q = np.arange(num_queries)
        token_idx = (num_aux + halo[:, None] * num_queries + q[None, :]).reshape(-1)

        self.num_halo = halo.size
        self.num_cells = grid.num_cells
        self.num_queries = num_queries
        self.num_aux = num_aux
        self.num_global_cells = self.cell_ids.size
        self._halo_np = halo
        self._token_idx_np = token_idx
        self._parent_pos_np = parent_pos
        # zero-filled persistent buffers, filled in reset_parameters (meta-device construction)
        self.register_buffer("token_idx", torch.zeros(token_idx.size, dtype=torch.long))
        self.register_buffer("parent_pos", torch.zeros(halo.size, dtype=torch.long))

        if num_states == 1:
            assert dim_global == dim, (
                f"global latents (dim {dim_global}) are injected as is: need dim {dim}"
            )
            self.mlp = None
        else:
            self.mlp = MLP(
                num_states * dim_global,
                dim,
                num_layers=2,
                hidden_factor=hidden_factor,
                pre_layer_norm=False,
            )

    def reset_parameters(self) -> None:
        # Linear leaves are reset by reset_leaf_parameters before this
        self.token_idx.data.copy_(torch.from_numpy(self._token_idx_np))
        self.parent_pos.data.copy_(torch.from_numpy(self._parent_pos_np))

    def halo_mask(self) -> NDArray:
        """Boolean mask over the forecast-grid cells that are halo (filled by this module)."""
        mask = np.zeros(self.num_cells, dtype=bool)
        mask[self._halo_np] = True
        return mask

    def _halo(self, latents: torch.Tensor) -> torch.Tensor:
        """``(..., num_global_cells, num_states * dim_global)`` -> ``(..., num_halo, dim)``."""
        assert latents.shape[-2] == self.num_global_cells, (
            f"{latents.shape[-2]} global cells given, the forecast grid needs "
            f"{self.num_global_cells}"
        )
        if self.mlp is not None:
            latents = self.mlp(latents)
        return latents[..., self.parent_pos, :]

    def halo_tokens(self, latents: torch.Tensor) -> torch.Tensor:
        """``(..., num_global_cells, num_states * dim_global)`` -> ``(..., num_halo * Q, dim)``."""
        return self._halo(latents).repeat_interleave(self.num_queries, dim=-2)

    def halo_cells(self, latents: torch.Tensor) -> torch.Tensor:
        """
        Fusion branch at t0: ``(num_global_cells, num_states * dim_global)`` or
        ``(B, num_global_cells, num_states * dim_global)`` -> ``(B, num_cells, Q, dim)`` holding
        the halo latents in the halo cells and zeros in the footprint, to be summed with the
        encoder branches before the fusion stage.
        """
        halo = self._halo(latents)
        if halo.dim() == 2:
            halo = halo.unsqueeze(0)
        # halo cell indices, recovered from the persistent token positions
        cell_idx = (self.token_idx[:: self.num_queries] - self.num_aux) // self.num_queries
        halo = halo.unsqueeze(2).expand(-1, -1, self.num_queries, -1)
        out = halo.new_zeros((halo.shape[0], self.num_cells, self.num_queries, halo.shape[-1]))
        return out.index_copy(1, cell_idx, halo)

    def forward(self, tokens: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        """
        tokens: (B, num_aux + num_cells * Q, D); latents: (num_global_cells, num_states *
        dim_global) or (B, num_global_cells, num_states * dim_global). Returns a new tensor;
        footprint tokens are unchanged.
        """
        halo = self.halo_tokens(latents)
        if halo.dim() == 2:
            halo = halo.unsqueeze(0).expand(tokens.shape[0], -1, -1)
        return tokens.index_copy(1, self.token_idx, halo.to(tokens.dtype))
