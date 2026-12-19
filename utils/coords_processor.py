import torch
import torch.nn as nn
import torch.distributed as dist
import warnings


class CoordsProcessor(nn.Module):
    """
    Map image-normalized 2D coordinates to the model's target space:
      1) (Un)Contracts 2D coords with tanh.
      2) Keeps running mean/variance statistics of the contracted coords.
      3) (Un)Normalizes contracted coords with those statistics.

    Coordinates are (..., 2) in xy order. `image_size` is (H, W) of the
    coordinate units; GenPointsModel uses the default (1, 1) for image-normalized
    coordinates (which may lie outside the image).
    The running statistics are persistent buffers, so a checkpoint carries the
    normalization used at training time.
    """

    def __init__(
            self,
            image_size=(1, 1),
    ):
        super().__init__()

        self.image_W = image_size[1]
        self.image_H = image_size[0]

        self.dim_dict = {"2d": 2}

        self.tanh_scaling = 1.0  # > 1 to reduce saturation

        # Running statistics of the contracted 2D coordinates.
        self.register_buffer("running_mean_2d", torch.zeros(self.dim_dict["2d"], dtype=torch.float32))
        self.register_buffer("running_var_2d", torch.zeros(self.dim_dict["2d"], dtype=torch.float32))
        self.register_buffer("running_count_2d", torch.zeros(()))

    # ---------------------------------------------------------------------
    # 1. Contract / Uncontract for 2D
    # ---------------------------------------------------------------------
    def contract2d(self, points_2d):
        """
        Scale 2D coords into [-1, 1], then apply the tanh contraction.
        """
        assert points_2d.shape[-1] == 2
        points_2d = points_2d.clone()
        points_2d[..., 0] = points_2d[..., 0] / self.image_W * 2 - 1
        points_2d[..., 1] = points_2d[..., 1] / self.image_H * 2 - 1
        return torch.tanh(points_2d / self.tanh_scaling)

    def uncontract2d(self, points_2d):
        """
        Undo the tanh contraction, then scale 2D coords back out of [-1, 1].
        """
        assert points_2d.shape[-1] == 2
        points_2d = points_2d.clone()
        points_2d = torch.clamp(points_2d, -0.9999, 0.9999)
        points_2d = torch.atanh(points_2d) * self.tanh_scaling
        # The "2" factor is from the scaling -> [-1,1]
        points_2d = points_2d / 2 + 0.5
        points_2d[..., 0] *= self.image_W
        points_2d[..., 1] *= self.image_H
        return points_2d

    # ---------------------------------------------------------------------
    # 2. Stats update for each coordinate type
    # ---------------------------------------------------------------------
    @torch.no_grad()
    @torch.compiler.disable()
    def _update_stats_coords_type(self, x, coords_type):
        """
        Update the mean/var/count for the coordinate type (e.g. '2d'): batch
        statistics from sums of x and x^2, aggregated across DDP ranks when
        distributed, merged into the running statistics with Chan et al.'s
        pairwise update.
        The variance is unbiased (denominator N - 1).
        """
        x = x.float()  # do computations in float32 for stability

        mean_name = f"running_mean_{coords_type}"
        var_name = f"running_var_{coords_type}"
        count_name = f"running_count_{coords_type}"

        running_mean = getattr(self, mean_name)
        running_var = getattr(self, var_name)
        running_count = getattr(self, count_name)

        # ------------------------------------------------------------
        # 1) Convert local batch to raw sums and counts.
        #    We'll then all-reduce these if in DDP.
        # ------------------------------------------------------------
        device = x.device
        local_count = x.shape[0]

        # sum(x) and sum(x^2) over the batch
        sum_x = x.sum(dim=0)  # shape = (dim,)
        sum_x2 = (x * x).sum(dim=0)  # shape = (dim,)

        # ------------------------------------------------------------
        # 2) If we're in DDP, all-reduce these local sums so every rank
        #    sees the global sums. Otherwise, we just use local sums.
        # ------------------------------------------------------------
        if dist.is_initialized() and dist.get_world_size() > 1:
            combined = torch.cat([
                sum_x,
                sum_x2,
                torch.tensor([local_count], dtype=sum_x.dtype, device=device),
            ])
            dist.all_reduce(combined, op=dist.ReduceOp.SUM)

            dim = sum_x.shape[0]
            global_sum_x = combined[:dim]  # sum of x across all ranks
            global_sum_x2 = combined[dim: 2 * dim]  # sum of x^2 across all ranks
            global_count = combined[-1]

            # Convert back to int for clarity:
            global_count_int = int(global_count.item())
            if global_count_int <= 0:
                # Edge case: no data at all
                return

            # Global mean
            batch_mean = global_sum_x / global_count
            # Unbiased variance for the global batch:
            # Var = [ (sum of x^2) - N * mean^2 ] / (N - 1)
            # (assuming N>1)
            if global_count_int > 1:
                batch_var = (global_sum_x2 - global_count * (batch_mean ** 2)) / (global_count - 1)
            else:
                batch_var = torch.zeros_like(batch_mean)
            local_count = global_count_int
        else:
            # Single-process (or single-rank) case:
            # local_count, sum_x, sum_x2 are already correct.
            if local_count > 1:
                batch_mean = sum_x / local_count
                batch_var = (sum_x2 - local_count * (batch_mean ** 2)) / (local_count - 1)
            elif local_count == 1:
                # With a single sample, var=0
                batch_mean = sum_x
                batch_var = torch.zeros_like(batch_mean)
            else:
                # no data
                return

        # ------------------------------------------------------------
        # 3) Merge this "global batch" stats with the running stats
        #    with Chan et al.'s pairwise update (unbiased).
        # ------------------------------------------------------------
        if running_count.item() == 0:
            # If first time, just copy over from batch
            setattr(self, mean_name, batch_mean.clone())
            setattr(self, var_name, batch_var.clone())
            setattr(self, count_name, torch.tensor(
                float(local_count), dtype=torch.float32, device=device
            ))
        else:
            old_count = running_count.item()
            new_count = old_count + local_count

            delta_mean = batch_mean - running_mean
            # step 1: update mean
            new_mean = running_mean + delta_mean * (local_count / new_count)

            # step 2: update var
            # old M2 = running_var*(old_count-1)
            # new M2 from batch= batch_var*(local_count-1)
            # cross-term for shift in means
            m_a = running_var * (old_count - 1)
            m_b = batch_var * (local_count - 1)
            cross = delta_mean.pow(2) * (old_count * local_count / new_count)

            new_M2 = m_a + m_b + cross
            new_var = new_M2 / (new_count - 1) if new_count > 1 else new_M2

            # write back
            setattr(self, mean_name, new_mean)
            setattr(self, var_name, new_var)
            setattr(self, count_name, torch.tensor(
                float(new_count), dtype=torch.float32, device=device
            ))

    @torch.no_grad()
    @torch.compiler.disable()
    def update_stats(self, coords_2d):
        """
        Update the running 2D stats with contracted coords (..., 2).
        """
        if torch.isnan(coords_2d).any():
            warnings.warn("NaN in coords_2d. Skipping update.")
        else:
            flat = coords_2d.view(-1, self.dim_dict["2d"]) # (N,2)
            self._update_stats_coords_type(flat, "2d")

    # ---------------------------------------------------------------------
    # 3. Normalization / Unnormalization of contracted 2D coords
    # ---------------------------------------------------------------------
    def normalize(self, coords_2d):
        original_dtype = coords_2d.dtype
        x = coords_2d.float()  # do computations in float32 for stability
        x = (x - self.running_mean_2d) / (self.running_var_2d + 1e-7).sqrt()
        return x.to(original_dtype)

    def unnormalize(self, coords_2d):
        original_dtype = coords_2d.dtype
        x = coords_2d.float()  # do computations in float32 for stability
        x = x * (self.running_var_2d + 1e-7).sqrt() + self.running_mean_2d
        return x.to(original_dtype)

