import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np
import math

from models.dinov3_encoder import DINOv3Encoder
from models.utils import init_all_weights
from typing import List, Tuple, Optional
from timm.layers import Mlp
from models.position_encoding import rope_rotations, SinCosNDPosEmbed, compute_axial_cis_from_coords
from models.blocks import AttentionBlock, float32_in_eval, modulate

from models.prediction_module import FMPredictor
from utils.coords_processor import CoordsProcessor


def reduce_masked_token_metric(metric, mask):
    metric = metric.float()
    metric_mask = mask.to(metric.dtype)
    metric_sum = (metric * metric_mask).sum()
    metric_count = metric_mask.sum().to(metric.dtype)
    return metric_sum, metric_count


def build_t_bucket_statistics(t, values, mask, num_bins=10):
    values = values.float()
    bucket_loss_sum = torch.zeros(num_bins, dtype=torch.float32, device=values.device)
    bucket_count = torch.zeros(num_bins, dtype=torch.float32, device=values.device)

    if not mask.any().item():
        return bucket_loss_sum, bucket_count

    bucket_idx = torch.clamp((t.clamp(0, 1) * num_bins).to(torch.long), max=num_bins - 1)
    bucket_loss_sum.scatter_add_(0, bucket_idx[mask], values[mask])
    bucket_count.scatter_add_(0, bucket_idx[mask], torch.ones_like(values[mask], dtype=values.dtype))
    return bucket_loss_sum, bucket_count



def grid_points(size: int, height: float, width: float, device, center_xy=None) -> torch.Tensor:
    """Points of a size x size grid over a height x width rectangle, (size * size, 2) in (x, y) order.

    The rectangle is centred on center_xy, by default (width / 2, height / 2). The outer points
    keep a margin of width / 64 from every edge (the width also sets the vertical margin), and
    the points are listed row by row from the top.
    """
    margin = width / 64
    if center_xy is None:
        center_xy = (width / 2, height / 2)
    center_x, center_y = center_xy
    ys = torch.linspace(margin - height / 2 + center_y, height / 2 + center_y - margin, size, device=device)
    xs = torch.linspace(margin - width / 2 + center_x, width / 2 + center_x - margin, size, device=device)
    rows, columns = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([columns, rows], dim=-1).reshape(-1, 2)

def bilinear_sampler(image_features, points, mode='bilinear'):
    """Sample image features at image-normalized xy points with grid_sample.

    Points are mapped from [0, 1] to grid_sample's [-1, 1], with
    align_corners=False and border padding.

    Args:
        image_features: (B, C, H, W) tensor
        points: (B, N, 2) tensor of image-normalized xy coordinates
        mode: interpolation mode
    Returns:
        (B, N, C) tensor
    """
    points = points.clone()
    B, N, _ = points.shape

    # Convert [0, 1] to [-1, 1] for grid_sample.
    points[:, :, 0] = points[:, :, 0] * 2 - 1
    points[:, :, 1] = points[:, :, 1] * 2 - 1

    points = points.view(B, N, 1, 2)  # add extra placeholder dim for grid_sample

    points_features = F.grid_sample(image_features, points, align_corners=False, mode=mode, padding_mode="border")[:, :, :, 0]  # trim extra dim
    return points_features.permute(0, 2, 1).contiguous()  # (B, N, C)


class TimestepEmbedder(nn.Module):
    """
    Embeds flow times into vectors. The times are scaled by `time_factor`
    (GenPointsModel uses 1000 for times in [0, 1]) before the sinusoidal embedding.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256, time_factor=1):
        super().__init__()
        self.proj = nn.Linear(frequency_embedding_size, hidden_size, bias=True)
        self.frequency_embedding_size = frequency_embedding_size
        self.time_factor = time_factor

    def timestep_embedding(self, t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: (..., 1) tensor of times, scaled here by `time_factor`.
        :param dim: the even dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: a (..., dim) tensor of embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        assert t.shape[-1] == 1
        t = t * self.time_factor
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t.float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.proj(t_freq)
        return t_emb


class PointDecoderBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        vision_dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.,
        mlp_layer: nn.Module = Mlp,
        act_layer: nn.Module = lambda: nn.GELU(approximate="tanh"),
        qkv_bias: bool = True,
        qk_norm: bool = False,
        use_rope2d: bool = False,
    ):
        super().__init__()

        self.dim = dim
        self.num_heads = num_heads
        self.use_rope2d = use_rope2d

        self.query_condition_proj = nn.Linear(vision_dim, dim)
        self.modulation_proj = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim))

        # Frames without an observed image attend to this learned token instead.
        self.no_image_token = nn.Parameter(torch.zeros(1, 1, self.dim))

        self.time_block = AttentionBlock(
            dim=self.dim,
            num_heads=self.num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            act_layer=act_layer,
            mlp_layer=mlp_layer,
            causal=True,
            modulate_k=True,
        )

        self.image_token_proj = nn.Linear(vision_dim, dim)

        self.space_image2point_block = AttentionBlock(
            dim=self.dim,
            num_heads=self.num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            act_layer=act_layer,
            mlp_layer=mlp_layer,
            modulate_k=False,
        )

        self.space_point2point_block = AttentionBlock(
            dim=self.dim,
            num_heads=self.num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            act_layer=act_layer,
            mlp_layer=mlp_layer,
            modulate_k=True,
        )

    def init_weights(self):
        for name, module in self.named_children():
            if hasattr(module, "init_weights"):
                module.init_weights()
            else:
                init_all_weights(module)

        nn.init.normal_(self.query_condition_proj.weight, std=0.02)
        nn.init.normal_(self.image_token_proj.weight, std=0.02)

    def _space_blocks(
        self,
        tokens: torch.Tensor,                     # (B_fac, N_fac, T_suf, C), after temporal attention
        modulation: torch.Tensor,                 # (B_fac, N_fac, T_suf, C)
        image_kv: Tuple[torch.Tensor, torch.Tensor],  # image keys and values, each (T_img, heads, HW, head_dim)
        time_start: int,                          # window slot of tokens[:, :, 0]
        query_rope_embedding: Optional[torch.Tensor],
        B_fac: int,
        N_fac: int,
    ) -> torch.Tensor:
        """
        Run image-to-point and point-to-point attention on the slots from
        `time_start` on: the whole window when time_start is 0, the generated
        slots in cached sampling steps.
        """
        B_orig = 1
        N_orig = B_fac * N_fac
        _, _, T_suf, C = tokens.shape

        if T_suf == 0:
            return tokens  # (B_fac, N_fac, 0, C)

        T_img = image_kv[0].shape[0]

        # Undo factorization: (B_fac, N_fac, T_suf, C) -> (1, T_suf, N_orig, C)
        pt = tokens.reshape(B_orig, N_orig, T_suf, C).permute(0, 2, 1, 3).contiguous()
        mod = modulation.reshape(B_orig, N_orig, T_suf, C).permute(0, 2, 1, 3).contiguous()

        # Available images cover a contiguous prefix of the suffix. Derive its
        # length from shape metadata instead of synchronizing GPU masks.
        image_prefix = max(0, min(T_suf, T_img - time_start))
        out = torch.empty_like(pt)

        if image_prefix:
            n = image_prefix
            pt_with = pt[:, :n, :, :].reshape(n, N_orig, C)
            mod_with = mod[:, :n, :, :].reshape(n, N_orig, C)

            # Points of each frame attend to that frame's image tokens.
            frames = slice(time_start, time_start + n)
            pt_with = self.space_image2point_block(
                q=pt_with,
                modulation_q=mod_with,
                keys_values=(image_kv[0][frames], image_kv[1][frames]),
            )
            out[:, :n, :, :] = pt_with.view(1, n, N_orig, C)

        if image_prefix < T_suf:
            n = T_suf - image_prefix
            pt_wo = pt[:, image_prefix:, :, :].reshape(n, N_orig, C)
            mod_wo = mod[:, image_prefix:, :, :].reshape(n, N_orig, C)

            # Frames without images attend to the learned no_image_token.
            # The policy is shared by full-sequence and cached-suffix execution.
            img_uncond = self.no_image_token.repeat(n, 1, 1)
            pt_wo = self.space_image2point_block(
                q=pt_wo,
                k=img_uncond,
                modulation_q=mod_wo,
                modulation_k=None,
            )
            out[:, image_prefix:, :, :] = pt_wo.view(1, n, N_orig, C)

        # Redo factorization for point2point:
        # (1, T_suf, N_orig, C) -> (B_fac*T_suf, N_fac, C)
        out_pts = out.permute(0, 2, 1, 3).reshape(B_fac, N_fac, T_suf, C)
        out_pts = out_pts.permute(0, 2, 1, 3).reshape(B_fac * T_suf, N_fac, C)

        mod_pts = modulation.permute(0, 2, 1, 3).reshape(B_fac * T_suf, N_fac, C)

        rope_2d = None
        if self.use_rope2d:
            D = int(query_rope_embedding.shape[-1])
            rope_2d = (
                query_rope_embedding
                .repeat(1, 1, T_suf, 1)          # (B_fac, N_fac, T_suf, D)
                .permute(0, 2, 1, 3)             # (B_fac, T_suf, N_fac, D)
                .reshape(B_fac * T_suf, N_fac, D)
            )

        out_pts = self.space_point2point_block(
            q=out_pts,
            k=out_pts,
            modulation_q=mod_pts,
            modulation_k=mod_pts,
            rope=rope_2d,
        )

        out_pts = out_pts.view(B_fac, T_suf, N_fac, C).permute(0, 2, 1, 3).contiguous()
        return out_pts

    def forward(
        self,
        point_tokens,
        image_tokens=None,
        time_embedding=None,
        query_rope_embedding=None,
        query_condition=None,
        t_condition=None,
        kv_cache: Optional[dict] = None,
        time_start: int = 0,
    ):
        B_fac, N_fac, T, C = point_tokens.shape

        # Keys and values of the image tokens for point-to-image attention. They
        # depend only on the window's images, which stay fixed over the sampling
        # steps, so a window's cache keeps them from its first call.
        image_kv = None if kv_cache is None else kv_cache.get("image")
        if image_kv is None:
            B_img, HW, T_img, VC = image_tokens.shape
            assert B_img == 1
            image_tokens_proj = self.image_token_proj(image_tokens)  # (1, HW, T_img, C)
            image_kv = self.space_image2point_block.keys_values(
                image_tokens_proj.permute(0, 2, 1, 3).reshape(T_img, HW, C)
            )  # each (T_img, heads, HW, head_dim)
            if kv_cache is not None:
                kv_cache["image"] = image_kv

        # The decoder passes only the active slots, with their absolute RoPE phases.
        tokens = point_tokens.view(B_fac * N_fac, T, C)
        mod = self.modulation_proj(self.query_condition_proj(query_condition) + t_condition)
        mod = mod.view(B_fac * N_fac, T, C)
        attended = self.time_block(
            q=tokens,
            k=tokens,
            modulation_q=mod,
            modulation_k=mod,
            rope=time_embedding,
            kv_cache=kv_cache,
        )

        return self._space_blocks(
            tokens=attended.view(B_fac, N_fac, T, C),
            modulation=mod.view(B_fac, N_fac, T, C),
            image_kv=image_kv,
            time_start=time_start,
            query_rope_embedding=query_rope_embedding,
            B_fac=B_fac,
            N_fac=N_fac,
        )


class FinalLayer(nn.Module):
    """
    Output layer: adaptive layer norm modulated by the flow time and query
    condition, then a linear projection to the outputs.
    """
    def __init__(
            self,
            dim,
            vision_dim,
            out_dim,
    ):
        super().__init__()

        self.query_condition_proj = nn.Linear(vision_dim, dim)
        self.modulation_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

        self.norm_final = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.output = nn.Linear(dim, out_dim, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 2 * dim, bias=True)
        )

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

        nn.init.normal_(self.query_condition_proj.weight, std=0.02)

        # Zero-out output layers
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    @float32_in_eval
    def forward(
            self,
            x,
            query_condition,
            t_condition
    ):
        query_condition = self.query_condition_proj(query_condition)  # (B, N, 1, C)
        query_condition = query_condition.repeat(1, 1, x.shape[2], 1)  # (B, N, T, C)
        modulation = query_condition + t_condition  # (B, N, T, C)
        modulation = self.modulation_proj(modulation)  # (B, N, T, C)

        shift, scale = self.adaLN_modulation(modulation).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        return self.output(x)


class PointDecoder(nn.Module):
    """Point decoder: from noisy positions, flow times and the query, image and
    RoPE conditions, predicts each slot's flow velocity and visibility logit."""

    def __init__(
        self,
        dim: int,
        vision_dim: int,
        input_channels: int,
        output_channels: int,
        num_heads: int = 8,
        num_blocks: int = 6,
        mlp_ratio: float = 4.,
        mlp_layer: nn.Module = Mlp,
        act_layer: nn.Module = lambda: nn.GELU(approximate="tanh"),
        use_qknorm: bool = False,
        use_rope2d: bool = False,
        time_factor: int = 1,
    ):
        super().__init__()

        self.input_proj = nn.Linear(input_channels, dim)
        self.time_embed = TimestepEmbedder(dim, time_factor=time_factor)

        self.blocks = nn.ModuleList([
            PointDecoderBlock(
                dim=dim,
                vision_dim=vision_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                mlp_layer=mlp_layer,
                act_layer=act_layer,
                use_rope2d=use_rope2d,
                qk_norm=use_qknorm,
            ) for _ in range(num_blocks)
        ])

        self.final_layer = FinalLayer(
            dim=dim,
            vision_dim=vision_dim,
            out_dim=output_channels,
        )

    def init_weights(self):
        for name, module in self.named_children():
            if hasattr(module, "init_weights"):
                module.init_weights()
            else:
                init_all_weights(module)

        for block in self.blocks:
            block.init_weights()

        nn.init.xavier_uniform_(self.input_proj.weight)
        nn.init.normal_(self.time_embed.proj.weight, std=0.02)

    def forward(
        self,
        x,
        t,
        query_condition,
        image_tokens,
        time_embedding,
        query_rope_embedding,
        kv_cache: Optional[dict] = None,
        build_kv_cache: bool = False,
    ):
        """Predict (B, N, T, 3): two velocity channels and a visibility logit.

        Without a cache, every slot runs through the decoder. With a window
        cache (see FMPredictor.network_wrapper), the building call runs the
        whole window and stores the prefix outputs and the temporal keys and
        values of the whole window; later calls run only the slots after the
        prefix, attend to the stored prefix keys and values, and prepend the
        stored prefix outputs.
        """
        prefix = kv_cache["prefix_len"] if kv_cache is not None else 0
        start = 0 if build_kv_cache else prefix
        if start == x.size(2):
            x, t_condition = kv_cache["history"]
        else:
            x, t = x[:, :, start:], t[:, :, start:]
            # Evaluation projects the coordinates in float32, so the residual
            # stream stays float32.
            if self.training:
                x = self.input_proj(x)
            else:
                with torch.autocast(x.device.type, enabled=False):
                    x = self.input_proj(x.float())
            t_condition = self.time_embed(t)
            time_embedding = time_embedding[start:]

            for i, block in enumerate(self.blocks):
                x = block(
                    point_tokens=x,
                    image_tokens=image_tokens,
                    time_embedding=time_embedding,
                    query_rope_embedding=query_rope_embedding,
                    query_condition=query_condition,
                    t_condition=t_condition,
                    kv_cache=kv_cache["blocks"][i] if kv_cache is not None else None,
                    time_start=start,
                )

            # The final layer always processes the whole window: projecting only
            # the generated slots changes CUDA rounding and later Euler steps.
            if start:
                history, history_t = kv_cache["history"]
                x = torch.cat((history, x), dim=2)
                t_condition = torch.cat((history_t, t_condition), dim=2)
            elif prefix:
                kv_cache["history"] = (x[:, :, :prefix], t_condition[:, :, :prefix])

        return self.final_layer(
            x=x,
            query_condition=query_condition,
            t_condition=t_condition,
        )



class UpsampleBlock(nn.Module):
    """
    A simple upsampling block for feature map.
    """
    def __init__(self, C: int):
        super().__init__()
        self.conv = nn.Conv2d(C, C, 3, padding=1, groups=C, bias=False)
        self.norm = nn.LayerNorm(C, eps=1e-6)
        self.act = nn.GELU(approximate="tanh")
        self.proj = nn.Conv2d(C, C, 1, bias=True)

        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x:  [B, C, H,  W]
        """
        x = F.interpolate(x, scale_factor=2, mode="nearest")  # [B, C, 2H, 2W]
        y = self.conv(x)
        y = y.permute(0, 2, 3, 1)  # [B, 2H, 2W, C]
        y = self.norm(y)
        y = y.permute(0, 3, 1, 2)  # [B, C, 2H, 2W]
        y = self.act(y)
        y = self.proj(y)
        return x + y  # residual (identity at init)


def sliding_window_schedule(num_frames, drop_t, window_size, tracking_stride, forecasting_stride):
    """Frame ranges of the sliding-window sampling steps.

    Each step predicts frames [prediction_start, prediction_end) with the model
    window [context_start, prediction_end), which holds at most `window_size`
    frames. Steps advance by `tracking_stride` before `drop_t`, the first frame
    without image features, and by `forecasting_stride` from `drop_t` on; a
    tracking step that would pass `drop_t` ends exactly there.

    Example (num_frames=20, window_size=8, both strides 4):
      step0: pred=[0,4),   window=[0,4)
      step1: pred=[4,8),   window=[0,8)
      step2: pred=[8,12),  window=[4,12),  frames [0,4) leave the window
      step3: pred=[12,16), window=[8,16),  frames [4,8) leave the window
      step4: pred=[16,20), window=[12,20), frames [8,12) leave the window

    Returns:
        A list of (prediction_start, prediction_end, context_start) tuples.
    """
    schedule = []
    prediction_start = 0
    while prediction_start < num_frames:
        if prediction_start < drop_t:
            prediction_end = min(prediction_start + tracking_stride, drop_t, num_frames)
        else:
            prediction_end = min(prediction_start + forecasting_stride, num_frames)
        schedule.append((prediction_start, prediction_end, max(0, prediction_end - window_size)))
        prediction_start = prediction_end
    return schedule


def window_context_noise(
        selected_times,
        query_t,
        prediction_size,
        drop_t,
        num_frames,
        tracking_context_noise,
        forecasting_context_noise,
        dtype,
):
    """Context mask and context-noise levels of one sliding-window step.

    The predictor holds each slot in the context mask at its given position,
    noised to that slot's level (0 is clean, 1 is pure noise), and samples the
    other slots. The rule, in the order it is applied:
      - the context mask covers all but the last `prediction_size` slots;
      - the context-noise level follows the task of the whole call, not the
        slot's frame: a forecasting call (drop_t < num_frames, some frames
        without image features) uses `forecasting_context_noise` for all its
        context, also the frames it observed before drop_t; a tracking call
        (every frame has image features) uses `tracking_context_noise`;
      - only the clean query prefix (slot 0) gets 0,
        while the window's own copy of the query frame is a context slot
        and keeps its level, as in training;
      - slots before each point's query frame get 1;
      - the context mask also covers every slot at or before the query frame.

    Args:
        selected_times: (L,) long frame index of each model slot;
            slot 0 is the query prefix.
        query_t: (B, N) query frame of each point.
        prediction_size: number of trailing slots to predict.
        drop_t: first frame without image features.
        num_frames: number of frames in the sampled sequence.
        tracking_context_noise: context-noise level of a tracking call.
        forecasting_context_noise: context-noise level of a forecasting call.
        dtype: floating dtype of the noise levels.

    Returns:
        context_mask: (B, N, L, 1) bool.
        context_noise_levels: (B, N, L, 1) of `dtype`.
    """
    B, N = query_t.shape
    L = selected_times.shape[0]
    context_mask = torch.zeros((1, 1, L, 1), device=selected_times.device, dtype=torch.bool)
    context_mask[:, :, :-prediction_size] = True
    context_mask = context_mask.expand(B, N, L, 1).clone()

    slot_times = selected_times.view(1, 1, L, 1)
    level = forecasting_context_noise if drop_t < num_frames else tracking_context_noise
    context_noise_levels = torch.full_like(context_mask, level, dtype=dtype)

    query_times = query_t.view(B, N, 1, 1)
    context_noise_levels[:, :, 0] = 0
    context_noise_levels[slot_times < query_times] = 1
    context_mask[slot_times <= query_times] = True
    return context_mask, context_noise_levels


class GenPointsModel(nn.Module):
    """Point trajectory prediction by flow matching on DINOv3 features.

    Units and coordinate frames:
      - Coordinates are image-normalized xy: pixel coordinates divided by the
        image width and height, so 0 and 1 are the image borders; off-image
        labels are not clipped.
      - The decoder works in a target space: tanh(2c - 1) per axis,
        standardized with running per-axis statistics (CoordsProcessor).
        Query coordinate features use that space; spatial RoPE uses the
        image-normalized query coordinates.
      - Flow time t is 0 for data and 1 for noise (FMPredictor); the decoder
        embeds 1000 * t.
      - Trajectory slots: slot 0 is the clean query prefix, followed by the
        window's frames.
        Temporal RoPE uses source-frame offsets from the query frame.
    """

    def __init__(
        self,
        vision_backbone_code_dir,
        vision_backbone_weights_path,
        num_decoder_blocks,
        decoder_dim,
        decoder_heads,
        tracking_stride,
        forecasting_stride,
        compile_vision,
        image_size,
        predictor_tracking_context_noise,
        predictor_forecasting_context_noise,
        predictor_training_time_distribution,
        predictor_sampling_steps,
        predictor_t_randomness,
        predict_by,
        num_coords,
        loss_visibility_weight,
        upsample,
        use_qknorm,
        use_rope2d,
        query_rope_max_gap,
        query_rope_augmentation_prob,
    ):
        super().__init__()
        self.query_rope_max_gap = query_rope_max_gap
        self.query_rope_augmentation_prob = query_rope_augmentation_prob

        self.coords_processor = CoordsProcessor()

        self.vision_encoder = DINOv3Encoder(
            code_dir=vision_backbone_code_dir,
            weights_path=vision_backbone_weights_path,
            image_size=image_size,
        )
        self.patch_size = self.vision_encoder.patch_size

        if compile_vision:
            self.vision_encoder.compile()

        self.dim = decoder_dim
        self.num_heads = decoder_heads
        self.vision_dim = self.vision_encoder.total_dim
        self.image_size = image_size
        self.image_w = 1.0
        self.image_h = 1.0

        self.predict_by = predict_by

        # Sliding-window sampling strides before and after the first frame
        # without image features, and the context-noise levels of tracking and
        # forecasting calls (see window_context_noise).
        self.tracking_stride = tracking_stride
        self.forecasting_stride = forecasting_stride
        # A non-positive stride would never advance the window schedule.
        if self.tracking_stride <= 0 or self.forecasting_stride <= 0:
            raise ValueError("tracking_stride and forecasting_stride must be positive integers.")

        self.predictor_tracking_context_noise = predictor_tracking_context_noise
        self.predictor_forecasting_context_noise = predictor_forecasting_context_noise

        mlp_ratio = 4.
        act_layer = lambda: nn.GELU(approximate="tanh")
        mlp_layer = Mlp

        self.register_buffer("freqs_cis", rope_rotations(self.dim // self.num_heads, 1024))

        self.upsample = upsample
        if self.upsample > 1:
            assert self.upsample & (self.upsample - 1) == 0, "upsample must be a power of 2"
            self.image_patch_pos_embedding_proj = torch.nn.Sequential(
                nn.Linear(128 * 2 + 2, 128 * 2 + 2),
                nn.GELU(),
                nn.Linear(128 * 2 + 2, self.vision_dim)
            )
            self.upsample_block = nn.Sequential(*[
                UpsampleBlock(self.vision_dim) for _ in range(int(math.log2(self.upsample)))
            ])
            if compile_vision:
                self.upsample_block.compile()

        self.coords_embedding = SinCosNDPosEmbed(
            dims_per_D=128,
            temperature=10,
            include_input=True
        )
        # Query conditions embed only normalized 2D coordinates.
        self.coords_2d_embedding_proj = nn.Linear(128 * 2 + 2, self.vision_dim)

        # Decoder tokens carry noisy normalized (x, y) and a constant 0.5
        # visibility input. Outputs are 2D flow velocity and a visibility logit.
        self.decoder = PointDecoder(
            dim=self.dim,
            vision_dim=self.vision_dim,
            input_channels=3,
            output_channels=2 + 1,
            num_heads=self.num_heads,
            num_blocks=num_decoder_blocks,
            mlp_ratio=mlp_ratio,
            mlp_layer=mlp_layer,
            act_layer=act_layer,
            use_qknorm=use_qknorm,
            use_rope2d=use_rope2d,
            # Flow-matching times in [0, 1] are scaled before sinusoidal embedding.
            time_factor=1000,
        )

        self.predictor = FMPredictor(
            decoder=self.decoder,
            training_time_distribution=predictor_training_time_distribution,
            t_randomness=predictor_t_randomness,
            num_sampling_steps=predictor_sampling_steps,
            num_coords=num_coords,
            loss_visibility_weight=loss_visibility_weight,
        )

        self.init_weights()

    def init_weights(self):
        # Children initialize in registration order. The decoder is registered
        # only here, as `decoder`, so it is initialized once; `predictor` holds
        # no parameters.
        for name, module in self.named_children():
            if hasattr(module, "init_weights"):
                module.init_weights()
            else:
                init_all_weights(module)

        nn.init.zeros_(self.coords_2d_embedding_proj.weight)

        if self.upsample > 1:
            nn.init.zeros_(self.image_patch_pos_embedding_proj[-1].weight)

    def process_coords(self, coords_2d):
        """
        Embed normalized 2D coordinates for the query condition.

        :param coords_2d: (B, N, T, 2)
        :return: (B, N, T, vision_dim)
        """
        coords_2d_embedding = self.coords_embedding(coords_2d)
        return self.coords_2d_embedding_proj(coords_2d_embedding)

    def forward_vision(self, images, reshape=False):
        B, T, _, image_h, image_w = images.shape
        # Datasets deliver float16 images. Under bfloat16 autocast the patch convolution casts
        # them itself; float32 inference (training.mixed_precision=no) needs float32 inputs.
        # float16 -> float32 is exact, so the autocast result is unchanged.
        images = images.view(B * T, 3, image_h, image_w).float()
        vision_features = self.vision_encoder(images)  # (B*T, H/16 * W/16, C)

        if self.upsample > 1:

            vision_features = vision_features.view(B * T, image_h // self.patch_size, image_w // self.patch_size, self.vision_dim).permute(0, 3, 1, 2)  # (B*T, C, H, W)
            vision_features = self.upsample_block(vision_features).permute(0, 2, 3, 1).contiguous()  # (B*T, H*upsample, W*upsample, C)

            vision_features = vision_features.view(B, T, -1, self.vision_dim)

            image_h, image_w = image_h * self.upsample, image_w * self.upsample

            # Edge-aligned grid over the upsampled feature map in [-1, 1],
            # contracted with tanh like the target coordinates.
            grid_y = torch.linspace(-1, 1, image_h // self.patch_size, device=images.device)
            grid_x = torch.linspace(-1, 1, image_w // self.patch_size, device=images.device)
            grid_y, grid_x = torch.meshgrid(grid_y, grid_x, indexing='ij')  # (H, W)
            patch_grid = torch.stack([grid_x, grid_y], dim=-1)  # (H, W, 2)
            patch_grid = torch.tanh(patch_grid)
            patch_grid = patch_grid.unsqueeze(0).unsqueeze(0).expand(B, T, -1, -1, -1)  # (B, T, H, W, 2)

            image_patch_pos_embedding = self.coords_embedding(patch_grid)
            image_patch_pos_embedding = self.image_patch_pos_embedding_proj(image_patch_pos_embedding)
            vision_features = vision_features + image_patch_pos_embedding.view(B, T, -1, self.vision_dim)
        else:
            vision_features = vision_features.view(B, T, -1, self.vision_dim)

        if reshape:
            _, _, L, _ = vision_features.shape
            assert L == image_h * image_w / (self.patch_size * self.patch_size), f"Vision features shape mismatch with image size, image_h={image_h}, L={L}, patch_size={self.patch_size}"
            vision_features = vision_features.view(B, T, image_h // self.patch_size, image_w // self.patch_size, self.vision_dim)  # (B, T, Hf, Wf, C)

        return vision_features  # (B, T, Hf * Wf, C), or (B, T, Hf, Wf, C) if reshape=True; Hf = img_h * upsample / 16

    def _initialize_query_condition(self, batch_size, num_points, device):
        query_condition = torch.zeros((batch_size, num_points, 1, self.vision_dim), device=device)
        query_rope_embedding = torch.zeros(
            (batch_size, num_points, 1, self.dim // self.num_heads // 2),
            device=device,
            dtype=self.freqs_cis.dtype,
        )
        return query_condition, query_rope_embedding

    def _build_query_condition(
        self,
        query_t,
        coords_2d,
        coords_2d_normalized,
        image_feature_getter,
    ):
        """
        Build query condition and query RoPE embedding.

        Args:
            query_t: (B, N)
            coords_2d: (B, N, T, 2) image-normalized xy (0 and 1 are the image borders)
            coords_2d_normalized: (B, N, T, 2) normalized coordinates
            image_feature_getter: callable(query_t_select) -> (B, Hf, Wf, C)
        """
        B, N = query_t.shape
        query_condition, query_rope_embedding = self._initialize_query_condition(B, N, coords_2d.device)

        query_t_flat = query_t[0]
        unique_query_t = torch.unique(query_t_flat)

        for query_t_select in unique_query_t:
            query_t_select_coord_mask = query_t_flat == query_t_select
            coords_2d_query = coords_2d[:, query_t_select_coord_mask][:, :, query_t_select]
            n_select = coords_2d_query.shape[1]

            query_rope_embedding[:, query_t_select_coord_mask] = compute_axial_cis_from_coords(
                coords_2d_query.unsqueeze(-2),
                dim=self.dim // self.num_heads,
            )

            image_features_query = image_feature_getter(query_t_select)
            image_features_query = image_features_query.permute(0, 3, 1, 2)

            point_vision_condition_query = bilinear_sampler(
                image_features_query,
                coords_2d_query,
            ).view(B, n_select, 1, self.vision_dim)

            point_position_condition_query = self.process_coords(
                coords_2d_normalized[:, query_t_select_coord_mask][:, :, query_t_select: query_t_select + 1],
            )

            query_condition[:, query_t_select_coord_mask] = (
                point_position_condition_query.to(query_condition) + point_vision_condition_query
            )

        return query_condition, query_rope_embedding

    def _build_train_rope_time_indices(
        self, window_frames: int, frame_times: torch.Tensor,
    ) -> torch.Tensor:
        """Build query-relative positions with training gap augmentation."""
        rope_capacity = self.freqs_cis.shape[0]

        # Seed the local augmentation generator with one global NumPy draw.
        augmentation_seed = np.random.randint(0, rope_capacity - window_frames + 1)
        return self._build_query_rope_time_indices(
            frame_times, frame_times[1:], rng=np.random.default_rng(augmentation_seed),
        )

    def _build_query_rope_time_indices(self, frame_times, window_times, rng=None):
        """Translate the complete window; keep query zero and local spacing exact.

        Source-frame timestamps determine direction and query overlap. Training
        may enlarge an outside query's gap, without changing motion targets.
        """
        offsets = frame_times - frame_times[0]
        first = (window_times[0] - frame_times[0]).item()
        last = (window_times[-1] - frame_times[0]).item()
        if first > 0:
            gap, direction = first, 1
        elif last < 0:
            gap, direction = -last, -1
        else:
            return offsets

        encoded_gap = min(gap, self.query_rope_max_gap)
        if rng is not None and rng.random() < self.query_rope_augmentation_prob:
            encoded_gap = rng.integers(encoded_gap, self.query_rope_max_gap + 1)
        offsets = offsets + direction * (encoded_gap - gap)
        offsets[frame_times == frame_times[0]] = 0
        return offsets

    def _build_sample_rope_time_indices(
        self,
        window_times: List[int],
        device: torch.device,
    ) -> torch.Tensor:
        """Build query-relative RoPE indices for the prefix and window."""
        selected_times = [0] + window_times
        return self._build_query_rope_time_indices(
            torch.tensor(selected_times, device=device, dtype=torch.long),
            torch.tensor(window_times, device=device, dtype=torch.long),
        )

    @torch.no_grad()
    def sample(
            self,
            images,
            query_t,
            coords_2d,
            visibility,
            coords_2d_normalized,
            sampling_image_drop_start_t,
            window_size,
            point_groups=1,
    ):
        """
        Sliding-window inference. `sliding_window_schedule` gives each step's
        predicted frames and model window: tracking_stride before the first
        frame without image features (sampling_image_drop_start_t) and
        forecasting_stride from that frame on. `window_context_noise` gives the
        context mask and context-noise levels of each window:
        predictor_forecasting_context_noise throughout a forecasting call
        (sampling_image_drop_start_t less than the number of frames), including its
        observed frames, and predictor_tracking_context_noise throughout a
        tracking call.

        Callers start every sequence at its query frame: the batch holds one
        video (B=1), every query_t is 0, and all queries use the image
        features of frame 0.

        The model context times of each step (selected_times) are
        [0] + window_times: the clean query prefix precedes the window even when
        the window contains frame 0, matching the training layout (for example
        [0, 0, 1, 2, 3]). RoPE indices are offsets relative to the query frame.

        `point_groups` splits the N points into that many equal, consecutive
        groups that share the images but are sampled independently: the
        decoder's batch axis holds groups of points that attend only within
        their group, as in factorized training, so one call samples several
        independent draws (for example validation repeats) of the same video.

        Returns normalized 2D positions (B, N, T, 2) and float visibility
        probabilities in [0, 1] (B, N, T, 1). Query-frame visibility is preserved.
        """

        B, N, _, _ = coords_2d.shape
        B, T, _, _, _ = images.shape

        visibility = visibility.to(torch.float32)

        drop_t = int(sampling_image_drop_start_t)
        drop_t = max(0, min(drop_t, T))  # valid boundary in [0, T]

        # ---- prepare query & condition ----
        query_image_features = self.forward_vision(images[:, :1], reshape=True).squeeze(1)
        query_condition, query_rope_embedding = self._build_query_condition(
            query_t=query_t,
            coords_2d=coords_2d,
            coords_2d_normalized=coords_2d_normalized,
            image_feature_getter=lambda query_t_select: query_image_features,
        )

        position_pred = torch.zeros_like(coords_2d_normalized)
        position_pred[:, :, :1] = coords_2d_normalized[:, :, :1]

        visibility_pred = torch.zeros_like(visibility)
        visibility_pred[:, :, :1] = visibility[:, :, :1]

        # Image features of every frame before drop_t that a window still needs:
        # frame 0 (the query prefix of every window) and the frames from the
        # current context start on. Frame 0 is encoded above for the query and
        # again in the step that predicts it; every other frame is encoded once, in
        # the step that predicts it. The context start never decreases, so a frame
        # that has left the window is never needed again.
        previous_context_start = 0
        image_feature_cache = {}
        image_feature_cache[0] = query_image_features.flatten(1, 2)

        for prediction_start, prediction_end, context_start in sliding_window_schedule(
            T, drop_t, window_size, self.tracking_stride, self.forecasting_stride,
        ):
            prediction_size = prediction_end - prediction_start

            # Frames from drop_t on have no features to drop.
            for dropped_t in range(max(previous_context_start, 1), min(context_start, drop_t)):
                del image_feature_cache[dropped_t]

            # we need to compute image features only for [prediction_start, need_image_end)
            need_image_end = max(min(prediction_end, drop_t), prediction_start)

            if need_image_end > prediction_start:
                images_window_new = images[:, prediction_start:need_image_end]
                image_features_new = self.forward_vision(images_window_new).permute(0, 2, 1, 3).contiguous()
                for local_idx, frame_t in enumerate(range(prediction_start, need_image_end)):
                    image_feature_cache[frame_t] = image_features_new[:, :, local_idx, :].clone()

            window_times = list(range(context_start, prediction_end))
            # Match training: the clean query prefix precedes every window,
            # including a window that also contains query frame 0.
            selected_times_list = [0] + window_times
            selected_times = torch.tensor(selected_times_list, dtype=torch.long, device=images.device)
            rope_time_indices = self._build_sample_rope_time_indices(
                window_times=window_times,
                device=images.device,
            )

            # selected_times indexes the actual frame history; rope_time_indices gives positional times.
            time_embedding = self.freqs_cis.index_select(dim=0, index=rope_time_indices.abs())
            time_embedding = torch.where(
                (rope_time_indices < 0).unsqueeze(-1), time_embedding.conj(), time_embedding,
            )

            # ---- flow matching inputs ----
            position_queue = position_pred.index_select(dim=2, index=selected_times)
            visibility_queue = visibility_pred.index_select(dim=2, index=selected_times)

            # The observed slots (slot 0 and the window frames before drop_t)
            # form a prefix of the window; a missing frame raises a KeyError.
            image_condition_queue = torch.cat([
                image_feature_cache[frame_t].unsqueeze(2)
                for slot, frame_t in enumerate(selected_times_list)
                if slot == 0 or frame_t < drop_t
            ], dim=2)

            context_mask, context_noise_levels = window_context_noise(
                selected_times=selected_times,
                query_t=query_t,
                prediction_size=prediction_size,
                drop_t=drop_t,
                num_frames=T,
                tracking_context_noise=self.predictor_tracking_context_noise,
                forecasting_context_noise=self.predictor_forecasting_context_noise,
                dtype=position_queue.dtype,
            )

            def grouped(x):  # (1, N, ...) -> (point_groups, N / point_groups, ...)
                return x.reshape(point_groups, N // point_groups, *x.shape[2:])

            coords_pred_new, visibility_pred_new = self.predictor(
                position=grouped(position_queue),
                visibility=grouped(visibility_queue),
                image_condition=image_condition_queue,
                time_embedding=time_embedding,
                query_rope_embedding=grouped(query_rope_embedding),
                query_condition=grouped(query_condition),
                context_mask=grouped(context_mask),
                context_noise_levels=grouped(context_noise_levels),
                sampling=True,
            )

            coords_pred_new = coords_pred_new.reshape(B, N, -1, coords_pred_new.shape[-1])[:, :, -prediction_size:]
            visibility_pred_new = visibility_pred_new.reshape(B, N, -1, 1)[:, :, -prediction_size:]

            # Clip in standardized target units.
            coords_pred_new = coords_pred_new.detach().clamp(-10, 10)
            position_pred[:, :, prediction_start:prediction_end] = coords_pred_new
            visibility_pred[:, :, prediction_start:prediction_end] = visibility_pred_new

            previous_context_start = context_start

        return position_pred, visibility_pred

    def forward_train(
            self,
            images,
            query_t,
            coords_2d,
            visibility,
            validity,
            factorize_points,
            training_image_random_drop_start_t,
            training_image_random_drop_end_t,
            time_stamps,
    ):
        """Training loss of one clip (batch size 1).

        :param images: (B, T, C, H, W); slot 0 is the query frame, followed by
            the T - 1 window frames
        :param query_t: (B, N) query slot of each point
        :param coords_2d: (B, N, T, 2) image-normalized xy
        :param visibility: (B, N, T, 1)
        :param validity: (B, N, T, 1) bool supervision mask
        :param factorize_points: random point grouping (FMPredictor)
        :param training_image_random_drop_start_t, training_image_random_drop_end_t:
            the number of window frames with images is drawn from [start, end),
            capped at the window length
        :param time_stamps: (B, T) source-frame index of each slot
        :return: the scalar loss and a dict of detached diagnostics
        """

        device = images.device
        assert training_image_random_drop_start_t < training_image_random_drop_end_t

        coords_2d_contracted = self.coords_processor.contract2d(coords_2d)

        self.coords_processor.update_stats(coords_2d=coords_2d_contracted)

        coords_2d_normalized = self.coords_processor.normalize(coords_2d_contracted)

        # get sequence stats
        B, N, _, _ = coords_2d.shape
        B, T, _, _, _ = images.shape  # T slots: the query prefix and T - 1 window frames
        window_frames = T - 1
        if B != 1:
            raise ValueError("forward_train currently supports batch_size=1.")

        visibility = visibility.to(torch.long)  # (B, N, T, 1)

        # prepare query & condition
        query_t = query_t[0]  # (N,)

        # Encoded frames are sorted: the observed prefix (including slot 0)
        # comes first, followed by any additional frames needed for queries.
        observed = int(np.random.randint(training_image_random_drop_start_t, training_image_random_drop_end_t))
        image_count = 1 + min(window_frames, max(0, observed))
        encode_mask = torch.zeros(T, dtype=torch.bool, device=device)
        encode_mask[:image_count] = True
        encode_mask[torch.unique(query_t).long()] = True
        encode_idx = encode_mask.nonzero(as_tuple=True)[0]
        image_features = self.forward_vision(images.index_select(1, encode_idx), reshape=True)

        query_condition, query_rope_embedding = self._build_query_condition(
            query_t=query_t.view(B, N),
            coords_2d=coords_2d,
            coords_2d_normalized=coords_2d_normalized,
            image_feature_getter=lambda frame: image_features[:, torch.searchsorted(encode_idx, frame)],
        )

        rope_time_indices = self._build_train_rope_time_indices(
            window_frames=window_frames,
            frame_times=time_stamps[0],
        )
        # Every slot is used: the clean query prefix and each supervised window
        # slot, including a separately augmented view of the same source frame.
        # torch.randn_like follows its input's strides, so the positions are
        # made contiguous before the noise is drawn.
        position = coords_2d_normalized.contiguous()  # (B, N, T, 2)
        # Copy before invalidating the query prefix, so the caller's labels stay unchanged.
        validity = validity.clone(memory_format=torch.contiguous_format)
        validity[:, :, 0] = False

        # The loss covers the slots from each point's query slot on, except the
        # clean query prefix (slot 0).
        slots = torch.arange(T, device=device).view(1, 1, T)
        query_loss_mask = (slots >= query_t.view(B, N, 1)) & (slots != 0)  # (B, N, T)

        # Extra query frames must not become observed images for the decoder.
        image_condition = image_features[:, :image_count].flatten(2, 3).permute(0, 2, 1, 3)

        # Both coordinate channels are supervised wherever the label is valid.
        position_loss_mask = validity.expand(-1, -1, -1, 2).clone()
        visibility_loss_mask = validity

        time_embedding = self.freqs_cis.index_select(dim=0, index=rope_time_indices.abs())
        time_embedding = torch.where(
            (rope_time_indices < 0).unsqueeze(-1), time_embedding.conj(), time_embedding,
        )

        loss, loss_active_mask, predictor_diagnostics = self.predictor(
            position=position,
            visibility=visibility,
            image_condition=image_condition,
            time_embedding=time_embedding,
            query_rope_embedding=query_rope_embedding,
            query_condition=query_condition,
            position_loss_mask=position_loss_mask,
            visibility_loss_mask=visibility_loss_mask,
            factorize_points=factorize_points,
        )  # loss: (B, N, T)

        final_loss_mask = (query_loss_mask & loss_active_mask).to(loss.dtype)
        loss_denominator = final_loss_mask.sum().clamp_min(1.0)
        loss = (loss * final_loss_mask).sum() / loss_denominator
        loss_2d_mask = query_loss_mask & predictor_diagnostics["loss_2d_mask"]
        loss_2d_sum, loss_2d_count = reduce_masked_token_metric(
            predictor_diagnostics["loss_2d"],
            loss_2d_mask,
        )

        vis_loss_raw_mask = query_loss_mask & predictor_diagnostics["vis_loss_raw_mask"]
        vis_loss_raw_sum, vis_loss_raw_count = reduce_masked_token_metric(
            predictor_diagnostics["vis_loss_raw"],
            vis_loss_raw_mask,
        )

        t_bucket_loss_sum = torch.zeros(10, dtype=torch.float32, device=loss.device)
        t_bucket_count = torch.zeros(10, dtype=torch.float32, device=loss.device)
        factorized_num_points = predictor_diagnostics["factorized_num_points"]
        if factorize_points and factorized_num_points is not None:
            t_bucket_loss_sum, t_bucket_count = build_t_bucket_statistics(
                predictor_diagnostics["t"],
                predictor_diagnostics["loss_2d"],
                loss_2d_mask,
                num_bins=10,
            )

        train_log_payload = {
            "loss_2d_sum": loss_2d_sum.detach(),
            "loss_2d_count": loss_2d_count.detach(),
            "vis_loss_raw_sum": vis_loss_raw_sum.detach(),
            "vis_loss_raw_count": vis_loss_raw_count.detach(),
            "factorized_num_points": factorized_num_points,
            "t_bucket_loss_sum": t_bucket_loss_sum.detach(),
            "t_bucket_count": t_bucket_count.detach(),
        }

        return loss, train_log_payload

    def inner_predict(
            self,
            images,
            query_t,
            coords_2d,
            visibility,
            sampling_image_drop_start_t,
            window_size,
            point_groups=1,
    ):
        """

        :param images: (B, T, C, H, W)
        :param query_t: (B, N)
        :param coords_2d: (B, N, T, 2)
        :param visibility: (B, N, T, 1)
        :param point_groups: independently sampled point groups, see `sample`
        :return: 2D coordinates (B, N, T, 2), visibility probabilities (B, N, T, 1)
        """

        coords_2d_contracted = self.coords_processor.contract2d(coords_2d)

        coords_2d_normalized = self.coords_processor.normalize(coords_2d_contracted)

        coords_2d_pred_normalized, visibility_pred = self.sample(
            images,
            query_t,
            coords_2d,
            visibility,
            coords_2d_normalized,
            sampling_image_drop_start_t=sampling_image_drop_start_t,
            window_size=window_size,
            point_groups=point_groups,
        )

        coords_2d_pred_contracted = self.coords_processor.unnormalize(coords_2d_pred_normalized)
        coords_2d_pred = self.coords_processor.uncontract2d(coords_2d_pred_contracted)

        return coords_2d_pred, visibility_pred


    def predict_by_frame(
            self,
            images,
            query_t,
            coords_2d,
            visibility,
            use_support_points,
            sampling_image_drop_start_t,
            window_size,
            point_groups=1,
    ):
        """
        Predict the coordinates and visibility for the given images and query time.

        All query points that share a query frame are predicted together in one
        call. Tracking uses this mode only for validation during training, where
        it saves time; the reported tracking results come from predict_by_point.
        Forecasting uses this mode because it models all points jointly.

        :param images: (B, T, C, H, W)
        :param query_t: (B, N)
        :param coords_2d: (B, N, T, 2)
        :param visibility: (B, N, T, 1)
        :param point_groups: independently sampled, equal, consecutive point
            groups (see `sample`). Every group must hold the same query frames
            in the same order, so each query-frame subset splits into equal
            consecutive groups.
        :return: predicted 2D coordinates and float visibility probabilities
        """
        # Support points are appended after all points and would break the groups.
        if use_support_points and point_groups > 1:
            raise ValueError("point_groups > 1 cannot be combined with support points.")

        coords_2d_pred = torch.zeros_like(coords_2d)  # (B, N, T, 2)

        visibility_pred = torch.zeros_like(visibility, dtype=torch.float32)  # (B, N, T, 1)

        unique_query_t = torch.unique(query_t[0])

        for t in unique_query_t:

            query_mask = (query_t[0] == t)  # (N)
            coords_2d_t = coords_2d[:, query_mask][:, :, t:]  # (B, N', T-t, 2)
            visibility_t = visibility[:, query_mask][:, :, t:]  # (B, N', T-t, 1)

            images_t = images[:, t:]  # (B, T - t, C, H, W)

            B, N, T, _ = coords_2d_t.shape

            if use_support_points:

                # Support points share the query frame, which is frame 0 of the clipped
                # sequence. Per-frame support: a 5 x 5 global grid and, around each
                # point, a 6 x 6 local grid spanning 10% of image height and width.
                extra_coords_2d = [grid_points(5, self.image_h, self.image_w, coords_2d.device)]

                local_extent = (self.image_h * 0.1, self.image_w * 0.1)
                for i in range(N):
                    coord_2d = coords_2d_t[0, i, 0]  # (2,)
                    extra_coords_2d_i = grid_points(6, *local_extent, coords_2d.device, center_xy=coord_2d)
                    extra_coords_2d.append(extra_coords_2d_i)

                extra_coords_2d = torch.cat(extra_coords_2d, dim=0)
                extra_coords_2d = extra_coords_2d.unsqueeze(1).repeat(1, T, 1).unsqueeze(0)
                extra_visibility = torch.ones((1, extra_coords_2d.shape[1], T, 1), dtype=torch.bool, device=coords_2d.device)  # (1, N', T, 1)

                # Concatenate the extra points with the original coordinates
                coords_2d_t = torch.cat((coords_2d_t, extra_coords_2d), dim=1)
                visibility_t = torch.cat((visibility_t, extra_visibility), dim=1)

            coords_2d_pred_t, visibility_pred_t = self.inner_predict(
                images=images_t,
                query_t=torch.zeros(B, coords_2d_t.shape[1], dtype=torch.int, device=coords_2d.device),
                coords_2d=coords_2d_t,
                visibility=visibility_t,
                sampling_image_drop_start_t=sampling_image_drop_start_t,
                window_size=window_size,
                point_groups=point_groups,
            )

            # Remove the extra points from the predictions
            coords_2d_pred_t = coords_2d_pred_t[:, :N, :]
            visibility_pred_t = visibility_pred_t[:, :N, :]

            coords_2d_pred[:, query_mask, t:] = coords_2d_pred_t
            visibility_pred[:, query_mask, t:] = visibility_pred_t

        return coords_2d_pred, visibility_pred


    def predict_by_point(
            self,
            images,
            query_t,
            coords_2d,
            visibility,
            use_support_points,
            sampling_image_drop_start_t,
            window_size,
    ):
        """
        Predict the coordinates and visibility for the given images and query time.

        Each query point is predicted in its own call, together with only its
        support points when use_support_points is set. This matches the standard
        tracking benchmarks, where every query point is tracked independently;
        the reported tracking results (eval_tracking) come from this mode.

        :param images: (B, T, C, H, W)
        :param query_t: (B, N)
        :param coords_2d: (B, N, T, 2)
        :param visibility: (B, N, T, 1)
        :return: predicted 2D coordinates and float visibility probabilities
        """
        coords_2d_pred = torch.zeros_like(coords_2d)  # (B, N, T, 2)
        visibility_pred = torch.zeros_like(visibility, dtype=torch.float32)  # (B, N, T, 1)

        for i in range(coords_2d.shape[1]):

            t = query_t[0, i]

            coords_2d_t = coords_2d[:, i:i+1, t:]  # (B, 1, T-t, 2)
            visibility_t = visibility[:, i:i+1, t:]  # (B, 1, T-t, 1)

            images_t = images[:, t:]  # (B, T - t, C, H, W)

            B, N, T, _ = coords_2d_t.shape

            if use_support_points:

                # Support points share the query frame, which is frame 0 of the clipped
                # sequence. Per-query support: a 15 x 15 global grid and a 15 x 15 local
                # grid around the query spanning 10% of image height and width.
                extra_coords_2d = [grid_points(15, self.image_h, self.image_w, coords_2d.device)]

                local_extent = (self.image_h * 0.1, self.image_w * 0.1)

                coord_2d = coords_2d_t[0, 0, 0]  # (2,)
                extra_coords_2d_i = grid_points(15, *local_extent, coords_2d.device, center_xy=coord_2d)
                extra_coords_2d.append(extra_coords_2d_i)

                extra_coords_2d = torch.cat(extra_coords_2d, dim=0)
                extra_coords_2d = extra_coords_2d.unsqueeze(1).repeat(1, T, 1).unsqueeze(0)
                extra_visibility = torch.ones((1, extra_coords_2d.shape[1], T, 1), dtype=torch.bool, device=coords_2d.device)  # (1, N', T, 1)

                # Concatenate the extra points with the original coordinates
                coords_2d_t = torch.cat((coords_2d_t, extra_coords_2d), dim=1)
                visibility_t = torch.cat((visibility_t, extra_visibility), dim=1)

            coords_2d_pred_t, visibility_pred_t = self.inner_predict(
                images=images_t,
                query_t=torch.zeros(B, coords_2d_t.shape[1], dtype=torch.int, device=coords_2d.device),
                coords_2d=coords_2d_t,
                visibility=visibility_t,
                sampling_image_drop_start_t=sampling_image_drop_start_t,
                window_size=window_size,
            )

            coords_2d_pred_t = coords_2d_pred_t[:, :N, :]
            visibility_pred_t = visibility_pred_t[:, :N, :]

            coords_2d_pred[:, i:i + 1, t:] = coords_2d_pred_t
            visibility_pred[:, i:i + 1, t:] = visibility_pred_t

        return coords_2d_pred, visibility_pred


    def forward(
            self,
            images,
            query_t,
            coords_2d,
            visibility,
            validity=None,
            sampling=False,
            factorize_points=False,
            use_support_points=False,
            training_image_random_drop_start_t=None,
            training_image_random_drop_end_t=None,
            sampling_image_drop_start_t=None,
            window_size=None,
            time_stamps=None,
            point_groups=1,
            predict_by=None,
    ):
        # point_groups (sampling only) samples equal consecutive point groups
        # independently in one call, see `sample`. Point mode already predicts
        # every point separately, so it needs no grouping.
        if sampling:
            assert training_image_random_drop_start_t is None
            assert training_image_random_drop_end_t is None
            assert sampling_image_drop_start_t is not None
            assert window_size is not None
            predict_by = self.predict_by if predict_by is None else predict_by
            if predict_by == "frame":
                outputs = self.predict_by_frame(
                    images,
                    query_t,
                    coords_2d,
                    visibility,
                    use_support_points,
                    sampling_image_drop_start_t=sampling_image_drop_start_t,
                    window_size=window_size,
                    point_groups=point_groups,
                )
            elif predict_by == "point":
                outputs = self.predict_by_point(
                    images,
                    query_t,
                    coords_2d,
                    visibility,
                    use_support_points,
                    sampling_image_drop_start_t=sampling_image_drop_start_t,
                    window_size=window_size,
                )
            else:
                raise ValueError(f"Unknown predict_by mode: {predict_by}")
            return outputs
        else:
            assert use_support_points is False
            assert training_image_random_drop_start_t is not None
            assert training_image_random_drop_end_t is not None
            assert sampling_image_drop_start_t is None
            return self.forward_train(
                images,
                query_t,
                coords_2d,
                visibility,
                validity=validity,
                factorize_points=factorize_points,
                training_image_random_drop_start_t=training_image_random_drop_start_t,
                training_image_random_drop_end_t=training_image_random_drop_end_t,
                time_stamps=time_stamps,
            )

