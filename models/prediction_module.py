import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Optional
import numpy as np


TRAIN_DIAGNOSTIC_KEYS = (
    "t",
    "loss_2d",
    "loss_2d_mask",
    "vis_loss_raw",
    "vis_loss_raw_mask",
)


def reduce_position_loss(position_loss, position_loss_mask):
    masked_position_loss = position_loss * position_loss_mask.to(position_loss)
    valid_count = position_loss_mask.sum(dim=-1).clamp_min(1).to(position_loss)
    return masked_position_loss.sum(dim=-1) / valid_count


class FMPredictor(nn.Module):
    """Flow matching of point trajectories with the point decoder.

    Positions are in GenPointsModel's target coordinate space. Flow time t is 0 for
    data and 1 for noise. Training draws t from `training_time_distribution`,
    forms t * noise + (1 - t) * data and regresses the velocity noise - data;
    sampling integrates that velocity with Euler steps on a uniform time grid
    from t=1 to t=0.

    Shapes: B is the decoder batch, which holds point groups of one video
    (training point grouping, or independently sampled groups); N points per
    group; T trajectory slots, slot 0 being the clean query prefix.
    """

    LOGNORM_MEAN = -1.25
    LOGNORM_STD = 1.5

    def __init__(
        self,
        decoder,
        training_time_distribution,
        t_randomness,
        num_sampling_steps,
        num_coords,
        loss_visibility_weight,
    ):
        super().__init__()

        self.num_coords = num_coords
        self.N_factors = None
        # Axes that share one training flow time: "BT" draws one per point
        # group and slot, "B" one per point group.
        self.t_randomness = t_randomness

        # GenPointsModel owns and registers the decoder as `decoder`. This reference is
        # deliberately unregistered, so FMPredictor holds no parameters and the
        # decoder's weights are saved and initialized only through GenPointsModel.
        object.__setattr__(self, "decoder", decoder)
        self.training_time_distribution = training_time_distribution
        self.num_sampling_steps = num_sampling_steps
        self.loss_visibility_weight = loss_visibility_weight

    def _get_t_random_shape(self, shape):
        B, N, T, _ = shape
        if self.t_randomness == "B":
            return (B, 1, 1, 1)
        elif self.t_randomness == "BT":
            return (B, 1, T, 1)
        else:
            raise ValueError(f"Unknown t_randomness: {self.t_randomness}. It should be 'B' or 'BT'.")

    def sample_training_times(self, shape, device):
        """Draw training flow times; t_randomness sets which axes share one draw.

        "lognorm" is the logit-normal law sigmoid(N(-1.25, 1.5^2)). "uniform" draws from [0, 1).
        """
        B, N, T, _ = shape
        random_shape = self._get_t_random_shape(shape)

        if self.training_time_distribution == "lognorm":
            t = torch.randn(random_shape, device=device) * self.LOGNORM_STD + self.LOGNORM_MEAN
            t = torch.sigmoid(t)
            return t.expand(B, N, T, 1).clone()

        if self.training_time_distribution == "uniform":
            t = torch.rand(random_shape, device=device)
            return t.expand(B, N, T, 1).clone()

        raise NotImplementedError(f"Unknown training time distribution: {self.training_time_distribution}")


    def _forward_train_factorize(
            self,
            position,
            visibility,
            image_condition,
            time_embedding,
            query_rope_embedding,
            query_condition,
            position_loss_mask,
            visibility_loss_mask,
    ):
        """Training loss with random point grouping.

        Randomly permuted points are split into equal groups whose size is a
        random divisor of N; points attend only within their group. Outputs are
        restored to the original point order.
        """
        B, N, _, C = query_condition.shape
        _, _, T, C_x = position.shape
        _, _, _, C_head = query_rope_embedding.shape

        perm = torch.randperm(N, device=position.device)
        if self.N_factors is None:
            self.N_factors = [f for f in range(1, N + 1) if N % f == 0]
        _N = np.random.choice(self.N_factors)

        position = position[:, perm, :, :]  # (B, N, T, C_x)
        visibility = visibility[:, perm, :, :]  # (B, N, T, 1)
        query_condition = query_condition[:, perm, :, :]  # (B, N, 1, C)
        query_rope_embedding = query_rope_embedding[:, perm, :, :]  # (B, N, 1, C_head)
        position_loss_mask = position_loss_mask[:, perm, :, :]  # (B, N, T, C_x)
        visibility_loss_mask = visibility_loss_mask[:, perm, :, :]  # (B, N, T, 1)

        # The decoder batch axis now holds the N / _N point groups.
        _B = N // _N * B
        query_condition = query_condition.view(_B, _N, 1, C)
        query_rope_embedding = query_rope_embedding.view(_B, _N, 1, C_head)
        position = position.view(_B, _N, T, C_x)
        visibility = visibility.view(_B, _N, T, 1)
        position_loss_mask = position_loss_mask.view(_B, _N, T, C_x)
        visibility_loss_mask = visibility_loss_mask.view(_B, _N, T, 1)

        loss, loss_active_mask, diagnostics = self.forward_train(
            position=position,
            visibility=visibility,
            image_condition=image_condition,
            time_embedding=time_embedding,
            query_rope_embedding=query_rope_embedding,
            query_condition=query_condition,
            position_loss_mask=position_loss_mask,
            visibility_loss_mask=visibility_loss_mask,
        )

        # Restore the original point order of the loss, its mask and every
        # per-slot diagnostic.
        inv_perm = torch.argsort(perm)
        loss = loss.reshape(B, N, T)[:, inv_perm, :]  # (B, N, T)
        loss_active_mask = loss_active_mask.reshape(B, N, T)[:, inv_perm, :]  # (B, N, T)
        for key in TRAIN_DIAGNOSTIC_KEYS:
            diagnostics[key] = diagnostics[key].reshape(B, N, T)[:, inv_perm, :]
        diagnostics["factorized_num_points"] = int(_N)

        return loss, loss_active_mask, diagnostics

    def forward(
            self,
            position,
            visibility,
            image_condition,
            time_embedding,
            query_rope_embedding,
            query_condition,
            position_loss_mask=None,
            visibility_loss_mask=None,
            context_mask=None,
            context_noise_levels=None,
            sampling=False,
            factorize_points=False,
    ):
        """Training loss (sampling=False) or sampled positions and visibility.

        Training with factorize_points groups the points randomly (see
        `_forward_train_factorize`); without it, all points form one group.
        Sampling uses the groups already on the batch axis.
        """

        if not sampling:  # training (one clip; GenPointsModel.forward_train checks the batch size)
            assert query_condition.shape[1] == self.num_coords

            if factorize_points:
                loss, loss_active_mask, diagnostics = self._forward_train_factorize(
                    position=position,
                    visibility=visibility,
                    image_condition=image_condition,
                    time_embedding=time_embedding,
                    query_rope_embedding=query_rope_embedding,
                    query_condition=query_condition,
                    position_loss_mask=position_loss_mask,
                    visibility_loss_mask=visibility_loss_mask,
                )
            else:
                loss, loss_active_mask, diagnostics = self.forward_train(
                    position=position,
                    visibility=visibility,
                    image_condition=image_condition,
                    time_embedding=time_embedding,
                    query_rope_embedding=query_rope_embedding,
                    query_condition=query_condition,
                    position_loss_mask=position_loss_mask,
                    visibility_loss_mask=visibility_loss_mask,
                )
            return loss, loss_active_mask, diagnostics

        else:  # inference
            assert not factorize_points
            position, visibility = self.forward_sample(
                position=position,
                visibility=visibility,
                image_condition=image_condition,
                time_embedding=time_embedding,
                query_rope_embedding=query_rope_embedding,
                query_condition=query_condition,
                context_mask=context_mask,
                context_noise_levels=context_noise_levels,
            )
            return position, visibility

    @staticmethod
    def _get_prefix_len_for_kv_cache(mask: torch.Tensor) -> int:
        """
        mask: (B, N, T, 1) boolean.
        Assumes identical across points and a prefix pattern True..True False..False.
        """
        m = mask[0, 0, :, 0].to(torch.bool)  # (T,)
        prefix_len = int(m.sum().item())
        if prefix_len == 0:
            return 0
        if not (m[:prefix_len].all() and (~m[prefix_len:]).all()):
            raise ValueError("kv_cache requires a prefix mask (all True then all False).")
        return prefix_len

    def network_wrapper(
        self,
        position_t,
        t,
        query_condition,
        image_tokens,
        time_embedding,
        query_rope_embedding,
        context_mask,
        context_noise_levels,
        position_0,
        context_noise,
        kv_cache: Optional[dict] = None,
        build_kv_cache: bool = False,
    ):
        """One velocity evaluation during sampling.

        Context slots (context_mask) enter as their given positions position_0
        noised to their context-noise level, with that level as their flow time;
        their velocity and visibility outputs are zeroed.

        The window cache is a dict built at the first evaluation:
          - "prefix_len": number of leading context slots, the same for every point;
          - "blocks": per decoder block, the image keys and values ("image") and
            the temporal keys and values of the whole window ("time_k", "time_v");
          - "history": decoder output and time condition of the prefix slots.
        """
        position_0_noised = context_noise_levels * context_noise + (1 - context_noise_levels) * position_0

        # Diffusion forcing: each context slot has its own noise level as flow time.
        t = torch.where(context_mask, context_noise_levels, t)
        position_t = torch.where(context_mask, position_0_noised, position_t)

        # initialize kv_cache container (per-window) once
        if build_kv_cache and kv_cache is None:
            prefix_len = self._get_prefix_len_for_kv_cache(context_mask)
            kv_cache = {
                "prefix_len": prefix_len,
                "blocks": [{"prefix_len": prefix_len} for _ in range(len(self.decoder.blocks))],
            }

        pred_t = self.decoder(
            # Visibility is a constant input, including in the context slots.
            x=torch.cat((position_t, torch.full_like(position_t[..., :1], 0.5)), dim=-1),
            t=t,
            query_condition=query_condition,
            image_tokens=image_tokens,
            time_embedding=time_embedding,
            query_rope_embedding=query_rope_embedding,
            kv_cache=kv_cache,
            build_kv_cache=build_kv_cache,
        )

        position_dx_t_pred, visibility_logits_pred = pred_t.split([position_0.shape[-1], 1], dim=-1)

        position_dx_t_pred[context_mask.expand_as(position_dx_t_pred)] = 0
        visibility_logits_pred[context_mask.expand_as(visibility_logits_pred)] = 0

        return position_dx_t_pred, visibility_logits_pred, kv_cache

    @torch.no_grad()
    def forward_sample(
        self,
        position,
        visibility,
        image_condition,
        time_embedding,
        query_rope_embedding,
        query_condition,
        context_mask,
        context_noise_levels,
    ):
        """Integrate with Euler on a uniform time grid from t=1 to t=0. Each
        velocity evaluation uses the same fixed context noise and window cache.
        Visibility comes from the final decoder evaluation, at the start
        of the last step.
        """
        B, N, T, C_pos = position.shape

        # Two Gaussian draws, in this order: the initial positions at t=1, where
        # context slots hold their given positions, and the fixed noise that
        # perturbs the context slots to their context-noise levels.
        position_t = torch.randn(B, N, T, C_pos, device=query_condition.device)
        position_t = torch.where(context_mask, position, position_t)

        time_grid = torch.linspace(1, 0, self.num_sampling_steps + 1)

        context_noise = torch.randn_like(position)

        # Build the cache at the first velocity evaluation and reuse it at
        # every later one: the keys and values of the window's images and,
        # since temporal attention is causal, those of its fixed context prefix.
        kv_cache = None

        for i in range(self.num_sampling_steps):
            t_val = time_grid[i]
            t_end = time_grid[i + 1]
            t_expanded = torch.full((B, N, T, 1), t_val, device=query_condition.device)

            position_dx_t, visibility_logits, kv_cache = self.network_wrapper(
                position_t=position_t,
                t=t_expanded,
                query_condition=query_condition,
                image_tokens=image_condition,
                time_embedding=time_embedding,
                query_rope_embedding=query_rope_embedding,
                context_mask=context_mask,
                context_noise_levels=context_noise_levels,
                position_0=position,
                context_noise=context_noise,
                kv_cache=kv_cache,
                build_kv_cache=kv_cache is None,
            )

            position_t = position_t + position_dx_t * (t_end - t_val)

            # Visibility is not integrated; use the final decoder evaluation.
            if i == self.num_sampling_steps - 1:
                visibility_prob = torch.sigmoid(visibility_logits)

        position_pred = torch.where(context_mask, position, position_t)
        visibility_pred = torch.where(context_mask, visibility, visibility_prob)

        return position_pred, visibility_pred

    def forward_train(
            self,
            position,
            visibility,
            image_condition,
            time_embedding,
            query_rope_embedding,
            query_condition,
            position_loss_mask,
            visibility_loss_mask,
    ):
        """Flow-matching loss of one decoder batch.

        :param position: (B, N, T, C_pos) target-space positions
        :param visibility: (B, N, T, 1)
        :param image_condition: (1, HW, T_img, VC) image tokens of the T_img observed slots
        :param time_embedding: (T, head_dim / 2) complex temporal RoPE
        :param query_rope_embedding: (B, N, 1, head_dim / 2) complex spatial RoPE of the queries
        :param query_condition: (B, N, 1, VC)
        :param position_loss_mask: (B, N, T, C_pos) supervised position channels
        :param visibility_loss_mask: (B, N, T, 1) supervised visibility labels
        :return: per-slot loss (B, N, T), the slots it supervises (B, N, T) and diagnostics
        """

        B, N, T, C_pos = position.shape

        t = self.sample_training_times((B, N, T, 1), position.device)  # (B, N, T, 1)

        # Slot 0 is the clean query prefix in every point group.
        t = t.clone()
        t[:, :, 0] = 0

        position_noise = torch.randn_like(position)
        position_t = t * position_noise + (1 - t) * position
        position_dx_t = position_noise - position

        pred_t = self.decoder(
            # The visibility label supervises the output; it is never an input.
            x=torch.cat((position_t, torch.full_like(position_t[..., :1], 0.5)), dim=-1),
            t=t,
            query_condition=query_condition,
            image_tokens=image_condition,
            time_embedding=time_embedding,
            query_rope_embedding=query_rope_embedding,
        )

        position_dx_t_pred, visibility_logits_pred = pred_t.split([C_pos, 1], dim=-1)

        # Squared error of the predicted flow velocity.
        position_loss_per_channel = torch.pow(position_dx_t_pred - position_dx_t, 2)

        position_loss = reduce_position_loss(position_loss_per_channel, position_loss_mask)
        # Slots with a supervised position channel or a supervised visibility label.
        loss_active_mask = position_loss_mask.any(dim=-1) | visibility_loss_mask.squeeze(-1)

        vis_loss_raw = F.binary_cross_entropy_with_logits(
            visibility_logits_pred.squeeze(-1),
            visibility.squeeze(-1).to(visibility_logits_pred),
            reduction="none"
        )
        visibility_loss = vis_loss_raw * visibility_loss_mask.squeeze(-1).to(vis_loss_raw)
        vis_loss_raw_mask = visibility_loss_mask.squeeze(-1)
        loss = position_loss + visibility_loss * self.loss_visibility_weight

        diagnostics = {
            "t": t.squeeze(-1),
            # The 2D diagnostic is the position loss over its supervised slots.
            "loss_2d": position_loss,
            "loss_2d_mask": position_loss_mask.any(dim=-1),
            "vis_loss_raw": vis_loss_raw,
            "vis_loss_raw_mask": vis_loss_raw_mask,
            "factorized_num_points": None,
        }

        return loss, loss_active_mask, diagnostics
