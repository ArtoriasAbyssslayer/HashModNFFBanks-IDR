# HashEmbedding Class

import numpy as np
import torch
import torch.nn as nn 
# Freuqency Encoding the auxiliary input features
from model.embeddings.frequency_enc import FourierFeature as FrequencyEncoding
"""
    Code Based on Ending Hsiao work on hashGridEmbedding image Features based on instant-ngp hashGridEncoding
    https://github.com/Ending2015a/hash-grid-encoding 
    The code has been modified based on the instant-ngp paper as I interpreted it 
"""
# ---- constants
HASH_PRIMES = [1,3,2654435761,805459861,3674653429,2097192037,1434869437,2165219737]
# _get_primes is deprecated and not used because I used fixed primes array 
def _get_primes(d: torch.Tensor):
    if  d < len(HASH_PRIMES):
        return HASH_PRIMES[:d]
    else:
        repeated_hash_primes = torch.tile(HASH_PRIMES, (d - len(HASH_PRIMES), 1))
        stacked_array = repeated_hash_primes.flatten()
        return stacked_array



# ---Multi Resolution HashGrid - Spatial Encoding ---


@torch.no_grad()
def hash_func(idx: torch.Tensor, primes: torch.Tensor, hashmap_size: int):
    d = idx.shape[-1]
    idx = (idx * primes[:d]) & 0xffffffff  # uint32
    for i in range(1, d):
        # bitwise xor
        idx[..., 0] ^= idx[..., i]
    # apply hash based on grid size
    return idx[..., 0] % hashmap_size

class _HashGridMLP(nn.Module):
    """
        Single Resolution Grid HashEmbedding Net

        Inputs:
            - dim : Input dimensions supports <= len(PRIMES)
            - n_features: Lookup table hash value size - max_points_per_level
            - hashmap_size: Size of the grid 
            - resolution: HashGrid Resolution
        Return:
            - forward->interpolated hash ids embeddings of the Inputs
        Training achieved due to the weight - lookup table mapping that nn.Embedding does and bpp is applicable
    """

    def __init__(self,dim: int,n_features: int,hashmap_size: int,resolution: float):
        super(_HashGridMLP,self).__init__()
        self.dim = dim
        self.n_features = n_features
        self.hashmap_size = hashmap_size
        self.resolution = resolution
        self.interpolate = False  # set by IDRNetwork from model.hash_interpolation
        
        # you can add more primes for supporting more dimensions
        assert self.dim <= len(HASH_PRIMES), \
        f"HashGrid only supports < {len(HASH_PRIMES)}-D inputs"

        # create look-up table
        embedding = nn.Embedding(hashmap_size, n_features)
        std = 1e-4
        # custom_kaiming_uniform_(embedding.weight, std = std, a=0)
        nn.init.uniform_(embedding.weight, -std, std) 
        self.embedding = embedding
        # not saved in checkpoints, moves with the module
        self.register_buffer('primes', torch.tensor(HASH_PRIMES), persistent=False)

        # create interpolation binary mask
        n_neigs = 1 << self.dim
        neigs = np.arange(n_neigs, dtype=np.int64).reshape((-1, 1))
        dims = np.arange(self.dim, dtype=np.int64).reshape((1, -1))
        bin_mask = torch.tensor(neigs & (1 << dims) == 0, dtype=bool) # (neig, dim)
        self.register_buffer('bin_mask', bin_mask, persistent=False)
    def forward(self, x: torch.Tensor,compute_grad=False)->torch.Tensor:
        # x: (b..., dim), torch.float32, range: [0, 1]
        bdims = len(x.shape[:-1])
        x = x * self.resolution
        if self.interpolate:
            xi = torch.floor(x).long()
            xf = x - xi
        else:
            # Thesis behaviour: xf is always 0, so every point takes its cell corner's value
            # unblended and no gradient reaches x. Published results depend on it.
            xi = x.long()
            xf = torch.zeros_like(x)
        # to match the input batch shape unsqueeze 
        xi = xi.unsqueeze(dim=-2) # (b..., 1, dim)
        xf = xf.unsqueeze(dim=-2) # (b..., 1, dim)
        # to match the input batch shape use bin_mask 
        bin_mask = self.bin_mask.reshape((1,)*bdims + self.bin_mask.shape)# (1..., neig, dim)
        # get neighbors' indices and weights on each dim
        inds = torch.where(bin_mask, xi, xi+1)# (b..., neig, dim)
        ws = torch.where(bin_mask, 1-xf, xf)# (b...., neig, dim)
        # aggregate nehgibors' interp weights - attention mechanism 
        w = ws.prod(dim=-1, keepdim=True) # (b..., neig, 1)
        # hash neighbors' id and look up table
        hash_ids = hash_func(inds, self.primes, self.hashmap_size)# (b..., neig)
        neig_data = self.embedding(hash_ids)# (b..., neig, feat)

        # interpolate neighbors' data
        return torch.sum(neig_data * w, dim=-2) # (b..., feat)


class MultiResHashGridMLP(nn.Module):
    def __init__(
            self,
            include_input: bool,
            in_dim: int,
            n_levels: int,
            max_points_per_level: int,
            log2_hashmap_size: int,
            base_resolution: int,
            desired_resolution: int):
        """
            Based on Nvidia's hash grid encoding
            https://nvlabs.github.io/instant-ngp/

            The output of this Multi-Resolution Hash Embedding is obviously the n_levels * max_points_per_level
            which is the voxel size of the hash grid encoding
        """
        super(MultiResHashGridMLP,self).__init__()
        self.include_input = include_input
        # from paper eq(3)
        import math
        beta_growth = math.exp((math.log(desired_resolution) - math.log(base_resolution)) / (n_levels - 1))

        levels = []
        for level_idx in range(n_levels):
            resolution = math.floor(base_resolution * (beta_growth ** level_idx))
            #self.register_buffer('current_res', resolution, persistent=False)
            self.hashmap_size = min(resolution ** in_dim,2 ** log2_hashmap_size)
            levels.append(
                _HashGridMLP(
                    in_dim,
                    max_points_per_level,
                    self.hashmap_size,
                    resolution))
            self.levels = nn.Sequential(*levels)
            if self.include_input == True:
                self.freq_encoding = FrequencyEncoding(in_dim,(math.log(desired_resolution) - math.log(base_resolution)) / (base_resolution - 1),num_channels=n_levels,include_input=True)  
            # Frequency Encoding Applied to Auxiliary Input which is concatenated to the HashGrid Embeddings
            if(include_input == True):
                output_dim = n_levels * max_points_per_level + (self.freq_encoding.embeddings_dim-in_dim)
                self.embeddings_dim = in_dim + output_dim
            else:
                self.embeddings_dim = n_levels * max_points_per_level
        self.smooth_interpolation = False
        sizes = [level.hashmap_size for level in self.levels]
        self.register_buffer('resolutions', torch.tensor([float(level.resolution) for level in self.levels]), persistent=False)
        self.register_buffer('sizes', torch.tensor(sizes), persistent=False)
        self.register_buffer('offsets', torch.tensor([0] + sizes[:-1]).cumsum(0), persistent=False)
                
                
    def forward(self, x: torch.Tensor,compute_grad=False)->torch.Tensor:
        " In forard return concatenated emmbedding grids in each level resolution." 
        grid = self.all_levels(x)
        return torch.cat([self.freq_encoding(x), grid], dim=-1) if self.include_input else grid

    def all_levels(self, x):
        """Same as joining level(x) of every level, but in one go: many small GPU operations are slow."""
        first = self.levels[0]
        scaled = x.unsqueeze(-2) * self.resolutions.to(x)[:, None]  # (b..., level, dim)
        if first.interpolate:
            cell = torch.floor(scaled).long()
            frac = (scaled - cell).unsqueeze(-2)
            if self.smooth_interpolation:
                frac = frac * frac * (3 - 2 * frac)
            corners = torch.where(first.bin_mask, cell.unsqueeze(-2), cell.unsqueeze(-2) + 1)  # (b..., level, neig, dim)
            weights = torch.where(first.bin_mask, 1 - frac, frac).prod(dim=-1, keepdim=True)
        else:
            # thesis behaviour: only the cell corner counts, see _HashGridMLP.forward
            corners = scaled.long().unsqueeze(-2)
            weights = None
        entries = hash_func(corners, first.primes, self.sizes[:, None]) + self.offsets[:, None]
        table = torch.cat([level.embedding.weight for level in self.levels])
        values = nn.functional.embedding(entries, table)  # (b..., level, neig, feat)
        values = values.squeeze(-2) if weights is None else (values * weights).sum(dim=-2)
        return values.flatten(-2)
