"""
    Neural Fourier Filter Bank arranged like a wavelet decomposition.

    A wavelet is a wave of one frequency band that is active in one place. Here each level of a hash grid covers one
    band: the grid says how strong the waves are at a point and where their crests lie, and the waves themselves have
    a wavelength that fits the size of the grid's cells. Every level doubles the frequency of the one before. The first
    layer of the network that follows weighs the bands and adds them up.
"""
import math

import torch
import torch.nn as nn

from model.embeddings.hashGridEmbedding import MultiResHashGridMLP


class WaveletFilterBank(nn.Module):
    def __init__(self, in_dim=3, n_levels=6, base_resolution=8, log2_hashmap_size=18, grid_features=4,
                 waves_per_level=16, bound=1.0, smooth=True, style_modulation=False):
        """smooth: finer bands start weaker, so that every band can bend the surface equally and none makes it
        rough. Their waves also run everywhere, and the grid strengthens or weakens them in places, which settles the
        overall shape sooner. Meant for the SDF. Colour may change abruptly, so it uses False.
        style_modulation: each band is steered by the next coarser one, see modulate()."""
        super().__init__()
        self.bound = bound
        self.always_on = 1.0 if smooth else 0.0
        self.n_levels = n_levels
        self.grid = MultiResHashGridMLP(False, in_dim, n_levels, grid_features, log2_hashmap_size,
                                        base_resolution, base_resolution * 2 ** (n_levels - 1))
        for level in self.grid.levels:
            level.interpolate = True
        self.grid.smooth_interpolation = True  # continuous normals across cell faces

        # wavelength of about four to eight cells, within one octave per level
        resolutions = self.grid.resolutions / (2 * bound)
        frequency = math.pi / 2 * resolutions[:, None] * 2 ** -torch.rand(n_levels, waves_per_level)
        directions = nn.functional.normalize(torch.randn(n_levels, waves_per_level, in_dim), dim=-1)
        self.register_buffer('waves', directions * frequency[..., None])
        self.register_buffer('strength', self.grid.resolutions[0] / self.grid.resolutions if smooth else torch.ones(n_levels))

        self.to_amplitude = nn.Parameter(torch.randn(n_levels, grid_features, waves_per_level) / math.sqrt(grid_features))
        self.to_phase = nn.Parameter(torch.randn(n_levels, grid_features, waves_per_level) / math.sqrt(grid_features))
        self.phase = nn.Parameter(2 * math.pi * torch.rand(n_levels, waves_per_level))
        self.style_modulation = style_modulation
        if style_modulation:
            # zero: starts out as the plain filter bank
            self.style = nn.Parameter(torch.zeros(n_levels - 1, waves_per_level, waves_per_level))
        self.embeddings_dim = in_dim + n_levels * waves_per_level

    def bands(self, x):
        """(points, level, wave), coarse to fine."""
        local = self.grid((x / self.bound + 1) / 2).unflatten(-1, (self.n_levels, -1))
        amplitude = torch.einsum('nlf,lfw->nlw', local, self.to_amplitude) + self.always_on
        phase = torch.einsum('nlf,lfw->nlw', local, self.to_phase) + self.phase
        bands = amplitude * torch.sin(torch.einsum('nd,lwd->nlw', x, self.waves) + phase)
        if self.style_modulation:
            bands = self.modulate(bands)
        return bands * self.strength[:, None]

    def modulate(self, bands):
        """Style attention from coarse to fine. In images, a wavelet tends to be strong where its coarser neighbour is,
        so each band decides, per wave, how much of the next finer band passes: from 0 to 2 times."""
        gates = 2 * torch.sigmoid(torch.einsum('nlw,lwv->nlv', bands[:, :-1], self.style))
        return torch.cat([bands[:, :1], bands[:, 1:] * gates], dim=1)

    def forward(self, x):
        return torch.cat([x, self.bands(x).flatten(-2)], dim=-1)
