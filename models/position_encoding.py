import torch
import torch.nn as nn
from timm.layers.pos_embed_sincos import freq_bands


class SinCosNDPosEmbed(nn.Module):
    def __init__(self, dims_per_D: int = 32, temperature: float = 10., include_input: bool = False):
        """
        Sinusoidal embedding of each axis of an Nd input.

        Args:
            dims_per_D: embedding width per input axis (even): sines and cosines
                of dims_per_D / 2 frequency bands
            temperature: temperature scaling for frequency bands
            include_input: also append the input itself, adding Nd channels
        """
        super().__init__()
        assert dims_per_D % 2 == 0, "dims_per_D must be even"
        pos_dim = dims_per_D // 2
        self.register_buffer("bands", freq_bands(pos_dim, temperature=temperature, step=1))  # (pos_dim,)
        self.include_input = include_input

    def forward(self, x):
        """
        Generate position embedding for a Nd input
        :param x: (*, Nd) input tensor
        :return: (*, Nd * dims_per_D) position embedding, (*, Nd * dims_per_D + Nd) with include_input
        """
        pos2 = x.unsqueeze(-1) * self.bands.unsqueeze(0)  # (*, Nd, pos_dim)
        pos_emb = torch.stack([torch.sin(pos2), torch.cos(pos2)], dim=-3).flatten(-3)  # (*, 2, Nd, pos_dim) -> (*, 2 * Nd * pos_dim) = (*, Nd * dims_per_D)
        if self.include_input:
            pos_emb = torch.cat([pos_emb, x], dim=-1)
        return pos_emb


def compute_axial_cis_from_coords(coords: torch.Tensor, dim: int, theta: float = 10000.0):
    """
    coords: tensor of shape (..., 2) where the last dim is [x, y]
    dim: rotary head dimension; x and y each use dim // 4 frequencies
    returns: complex tensor of shape (..., dim//2) = concat of x and y cis parts
    """
    assert coords.shape[-1] == 2, "coords must have shape (..., 2) for [x, y]."
    assert dim % 4 == 0, "rotary dim must be divisible by 4 for axial 2D."

    device = coords.device

    # Base frequencies (same for x and y), using every 4th index up to dim//4 terms
    # Matches: 1 / (theta ** (arange(0, dim, 4)[:dim//4] / dim))
    idx = torch.arange(0, dim, 4, device=device, dtype=torch.float32)[: (dim // 4)]
    base = idx / dim
    freqs_base = theta ** (-base)  # equivalent to 1.0 / (theta ** base)

    # Split coords into x and y and form angles by outer-like broadcast
    x = coords[..., 0]  # shape (...)
    y = coords[..., 1]  # shape (...)
    angles_x = x[..., None] * freqs_base  # shape (..., dim//4)
    angles_y = y[..., None] * freqs_base  # shape (..., dim//4)

    # Convert to cis = cos + i sin via torch.polar with unit magnitude
    cis_x = torch.polar(torch.ones_like(angles_x), angles_x)  # complex64/128 depending on dtype
    cis_y = torch.polar(torch.ones_like(angles_y), angles_y)

    return torch.cat([cis_x, cis_y], dim=-1)


def rope_rotations(head_dim: int, num_positions: int, theta: float = 10000.0) -> torch.Tensor:
    """Rotary position embedding (RoPE) rotations, (num_positions, head_dim // 2) complex64.

    Entry (p, k) is the unit complex number exp(i * p * theta^(-2k / head_dim)). Multiplying
    channel pair k of a query or key by it encodes position p (rotate_by_position).
    """
    pair_exponents = torch.arange(0, head_dim, 2)[: head_dim // 2].float() / head_dim
    frequencies = 1.0 / (theta ** pair_exponents)
    angles = torch.outer(torch.arange(num_positions), frequencies).float()
    return torch.polar(torch.ones_like(angles), angles)


def rotate_by_position(x: torch.Tensor, rotations: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to x, (B, L, H, D), with rotations (L, D / 2) or (B, L, D / 2).

    Consecutive channel pairs of x are taken as complex numbers and multiplied by the rotation of
    their position, the same rotation in every head. The product is computed in float32 and
    returned in x's dtype.
    """
    pairs = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))  # (B, L, H, D / 2)
    rotated = pairs * rotations.unsqueeze(-2)  # rotations broadcast over the heads
    return torch.view_as_real(rotated).flatten(-2).type_as(x)
