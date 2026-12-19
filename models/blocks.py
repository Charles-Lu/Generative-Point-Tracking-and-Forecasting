import functools

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from timm.layers import Mlp

from models.position_encoding import rotate_by_position


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


def float32_in_eval(method):
    """Run a module method in float32 outside autocast in eval mode.

    Evaluation computes the decoder's coordinate input projection, attention and
    final layer this way; training calls the method unchanged. Floating-point tensor arguments are cast to float32; complex RoPE
    tensors, masks, indices and other arguments pass unchanged.
    """
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        if self.training:
            return method(self, *args, **kwargs)
        args = [a.float() if torch.is_tensor(a) and a.is_floating_point() else a for a in args]
        kwargs = {k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in kwargs.items()}
        device = next(a for a in (*args, *kwargs.values()) if torch.is_tensor(a)).device
        with torch.autocast(device.type, enabled=False):
            return method(self, *args, **kwargs)
    return wrapper


class Attention(nn.Module):

    def __init__(
            self,
            dim: int,
            num_heads: int = 8,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            attn_drop: float = 0.,
            proj_drop: float = 0.,
            causal: bool = False,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.causal = causal

        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
        # QK normalization uses LayerNorm; the block pre-norms use RMSNorm.
        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    @float32_in_eval
    def keys_values(self, k_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Keys and values of `k_in` as the normal path of `forward` computes them:
        projected and normalized K, cast to V's dtype, and projected V (no RoPE).
        They depend only on `k_in`, so callers whose keys stay fixed across calls
        compute them once (image attention during sampling).

        Args:
            k_in: (B, L, C) tensor that is the exact *input* to k_proj/v_proj
                  (i.e., after any upstream norm/modulation).

        Returns:
            k: (B, H, L, D)
            v: (B, H, L, D)
        """
        B, L, C = k_in.shape

        v = self.v_proj(k_in).reshape(B, L, self.num_heads, self.head_dim)
        k = self.k_proj(k_in).reshape(B, L, self.num_heads, self.head_dim)

        k = self.k_norm(k)
        k = k.to(v.dtype)

        # (B, L, H, D) -> (B, H, L, D)
        k = k.permute(0, 2, 1, 3).contiguous()
        v = v.permute(0, 2, 1, 3).contiguous()
        return k, v

    def attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """
        Attention of q (B, N, C) to keys and values from `keys_values` (without
        RoPE): the normal path of `forward` after its key and value projections.
        """
        qB, qN, qC = q.shape

        qh = self.q_proj(q).reshape(qB, qN, self.num_heads, self.head_dim)
        qh = self.q_norm(qh).to(v.dtype)
        qh = qh.permute(0, 2, 1, 3).contiguous()

        xh = self._run_attention(qh, k, v, is_causal=self.causal)

        x = xh.transpose(1, 2).reshape(qB, qN, qC)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    def _run_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        is_causal: bool,
    ) -> torch.Tensor:
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=is_causal,
            dropout_p=self.attn_drop.p if self.training else 0.,
        )

    @float32_in_eval
    def forward(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor] = None,
        rope: torch.Tensor = None,
        kv_cache: Optional[dict] = None,
        keys_values: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Attend to image keys and values, or project the active tokens together.

        During sampling each causal layer owns a window-local K/V buffer. The
        first call projects the whole window. Subsequent calls supply just the
        suffix, including the corresponding slice of the rotary frequencies.
        kv_cache["prefix_len"] is the number of fixed context slots; "time_k"
        and "time_v" hold the keys and values of the whole window, (B, H, L, D).
        """
        if keys_values is not None:
            return self.attend(q, *keys_values)

        B, N, C = q.shape
        heads = (self.num_heads, self.head_dim)
        qh = self.q_proj(q).reshape(B, N, *heads)
        vh = self.v_proj(k).reshape(*k.shape[:2], *heads)
        kh = self.k_proj(k).reshape(*k.shape[:2], *heads)
        qh, kh = self.q_norm(qh), self.k_norm(kh)
        if rope is not None:
            qh, kh = rotate_by_position(qh, rope), rotate_by_position(kh, rope)

        qh = qh.to(vh.dtype).transpose(1, 2).contiguous()
        kh = kh.to(vh.dtype).transpose(1, 2).contiguous()
        vh = vh.transpose(1, 2).contiguous()

        if kv_cache is not None and kv_cache["prefix_len"]:
            if not self.causal:
                raise ValueError("Only causal attention has a fixed prefix.")
            if "time_k" in kv_cache:
                prefix = kv_cache["prefix_len"]
                kv_cache["time_k"][:, :, prefix:] = kh
                kv_cache["time_v"][:, :, prefix:] = vh
                kh, vh = kv_cache["time_k"], kv_cache["time_v"]
                # Pad the suffix queries in front so that SDPA's causal mask puts
                # them at their window positions; the padded rows are dropped below.
                qh = F.pad(qh, (0, 0, prefix, 0))
            else:
                kv_cache["time_k"], kv_cache["time_v"] = kh, vh

        # Attention over a single key returns its value (attention dropout is 0).
        if qh.size(2) == 1 and kh.size(2) == 1:
            xh = vh
        else:
            xh = self._run_attention(qh, kh, vh, is_causal=self.causal)
        if qh.size(2) != N:
            xh = xh[:, :, -N:].contiguous()

        x = xh.transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(x))


class AttentionBlock(nn.Module):
    """Attention of q to k, then an MLP, each after an RMSNorm pre-norm and
    with adaptive shift, scale and residual gate from `modulation_q`. The
    keys are modulated by `modulation_k` (modulate_k) or by a learned shift
    and scale."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.,
        causal: bool = False,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        act_layer: nn.Module = lambda: nn.GELU(approximate="tanh"),
        mlp_layer: nn.Module = Mlp,
        modulate_k: bool = False,
    ) -> None:
        super().__init__()

        self.modulate_k = modulate_k
        self.norm1q = nn.RMSNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm1k = nn.RMSNorm(dim, elementwise_affine=False, eps=1e-6)

        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            causal=causal,
        )

        self.norm2 = nn.RMSNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = mlp_layer(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
        )

        self.adaLN_modulation_q = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim, bias=True)
        )

        if self.modulate_k:
            self.adaLN_modulation_k = nn.Sequential(
                nn.SiLU(),
                nn.Linear(dim, 2 * dim, bias=True)
            )
        else:
            self.learnable_modulation_k = nn.Parameter(torch.zeros(1, 1, 2 * dim), requires_grad=True)

    def init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
                if module.weight is not None:
                    nn.init.constant_(module.weight, 1.0)
            elif isinstance(module, nn.RMSNorm):
                if module.weight is not None:
                    nn.init.constant_(module.weight, 1.0)

        nn.init.zeros_(self.adaLN_modulation_q[-1].weight)
        nn.init.zeros_(self.adaLN_modulation_q[-1].bias)
        if self.modulate_k:
            nn.init.zeros_(self.adaLN_modulation_k[-1].weight)
            nn.init.zeros_(self.adaLN_modulation_k[-1].bias)

    def _key_input(self, k: torch.Tensor, modulation_k: Optional[torch.Tensor]) -> torch.Tensor:
        """The input of the key and value projections: normalized and modulated k."""
        assert self.modulate_k == (modulation_k is not None)

        if modulation_k is not None:
            shift_msa_k, scale_msa_k = self.adaLN_modulation_k(modulation_k).chunk(2, dim=-1)
        else:
            shift_msa_k, scale_msa_k = self.learnable_modulation_k.chunk(2, dim=-1)

        return modulate(self.norm1k(k), shift_msa_k, scale_msa_k)

    def keys_values(
        self,
        k: torch.Tensor,
        modulation_k: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Attention keys and values of k, each (B, H, L, D), as `forward` computes them without RoPE."""
        return self.attn.keys_values(self._key_input(k, modulation_k))

    def forward(
        self,
        q: torch.Tensor,
        modulation_q: torch.Tensor,
        k: Optional[torch.Tensor] = None,
        modulation_k: Optional[torch.Tensor] = None,
        rope: torch.Tensor = None,
        kv_cache: Optional[dict] = None,
        keys_values: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Attention of q to k, then the MLP, each with a gated residual.

        `keys_values` replaces k with keys and values precomputed by
        `self.keys_values` (without RoPE), for keys that stay fixed across calls.
        """
        shift_msa_q, scale_msa_q, gate_msa_q, shift_mlp_q, scale_mlp_q, gate_mlp_q = \
            self.adaLN_modulation_q(modulation_q).chunk(6, dim=-1)

        q_in = modulate(self.norm1q(q), shift_msa_q, scale_msa_q)

        if keys_values is None:
            attention = self.attn(q_in, self._key_input(k, modulation_k), rope=rope, kv_cache=kv_cache)
        else:
            attention = self.attn(q_in, keys_values=keys_values)

        x = q + gate_msa_q * attention

        x = x + gate_mlp_q * self.mlp(
            modulate(self.norm2(x), shift_mlp_q, scale_mlp_q)
        )
        return x
