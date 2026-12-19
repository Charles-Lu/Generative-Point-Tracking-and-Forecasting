import torch
import torch.nn as nn
import numpy as np
from scipy import linalg


def tracking_metric_output_keys(dataset_name):
    """Keys of the values TAPVidMetrics returns, in return order, shared by validation and offline scoring.

    The names follow TAP-Vid's evaluation code (evaluation_datasets.py in tapnet). TAP-Vid
    scores positions of visible points only; the occluded-point and all-point averages
    extend its naming.
    """
    names = (
        "average_jaccard",
        "average_pts_within_thresh",
        "average_pts_within_thresh_occluded",
        "average_pts_within_thresh_all",
        "occlusion_accuracy",
        "pts_within_1",
        "pts_within_2",
        "pts_within_4",
        "pts_within_8",
        "pts_within_16",
    )
    return [dataset_name + "/" + name for name in names]


class MSE(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, gt, mask=None):
        if mask is not None:
            pred = pred[mask]
            gt = gt[mask]

        return ((gt - pred) ** 2).mean()


class TAPVidMetrics(nn.Module):
    """Tracking metrics with separate eligibility for extra coordinate scores.

    ``coordinate_validity`` excludes unannotated hidden positions from the
    hidden/all-point position scores. ``validity`` still governs visibility
    scoring and the standard visible-point/Jaccard metrics.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        coords_2d_pred,
        coords_2d_gt,
        visibility_pred,
        visibility_gt,
        query_t,
        validity=None,
        coordinate_validity=None,
    ):
        max_T = coords_2d_gt.shape[2]
        valid_T_mask = query_t[0] < max_T
        query_t = query_t[:, valid_T_mask]
        coords_2d_pred = coords_2d_pred[:, valid_T_mask]
        coords_2d_gt = coords_2d_gt[:, valid_T_mask]
        visibility_pred = visibility_pred[:, valid_T_mask, :, 0]
        visibility_gt = visibility_gt[:, valid_T_mask, :, 0]  # (B, N, T)
        if validity is None:
            validity = torch.ones_like(visibility_gt, dtype=torch.bool)
        else:
            validity = validity[:, valid_T_mask, :, 0].bool()
        if coordinate_validity is None:
            coordinate_validity = validity
        else:
            coordinate_validity = coordinate_validity[:, valid_T_mask, :, 0].bool()

        # Ensure boolean masks
        visibility_pred = visibility_pred.bool()
        visibility_gt = visibility_gt.bool()

        eye = torch.eye(coords_2d_gt.shape[2], dtype=torch.int, device=coords_2d_gt.device)  # (T, T)
        query_frame_to_eval_frames = torch.cumsum(eye, dim=1) - eye
        evaluation_points = (query_frame_to_eval_frames[query_t] > 0) & validity  # (B, N, T)
        coordinate_points = evaluation_points & coordinate_validity

        occ_acc = torch.sum(
            torch.eq(visibility_pred, visibility_gt) & evaluation_points,
            dim=[1, 2],
        ) / torch.sum(evaluation_points, dim=[1, 2])

        all_frac_within = []
        all_frac_within_invis = []
        all_frac_within_all = []
        all_jaccard = []

        for thresh in [1, 2, 4, 8, 16]:
            within_dist = torch.norm(coords_2d_pred - coords_2d_gt, dim=-1) < thresh  # (B, N, T)

            # -------- Visible accuracy --------
            is_correct_vis = within_dist & visibility_gt
            count_correct_vis = torch.sum(is_correct_vis & evaluation_points, dim=[1, 2])
            count_vis = torch.sum(visibility_gt & evaluation_points, dim=[1, 2])
            frac_vis = count_correct_vis / count_vis
            all_frac_within.append(frac_vis)

            # -------- Invisible accuracy --------
            invis_gt = ~visibility_gt
            count_correct_invis = torch.sum(within_dist & invis_gt & coordinate_points, dim=[1, 2])
            count_invis = torch.sum(invis_gt & coordinate_points, dim=[1, 2])
            frac_invis = torch.where(
                count_invis > 0,
                count_correct_invis / count_invis,
                torch.full_like(count_invis, float("nan"), dtype=torch.float)
            )
            all_frac_within_invis.append(frac_invis)

            # -------- All-points accuracy --------
            count_correct_all = torch.sum(within_dist & coordinate_points, dim=[1, 2])
            count_all = torch.sum(coordinate_points, dim=[1, 2])
            frac_all = torch.where(
                count_all > 0,
                count_correct_all / count_all,
                torch.full_like(count_all, float("nan"), dtype=torch.float)
            )
            all_frac_within_all.append(frac_all)

            # -------- Jaccard --------
            is_correct = is_correct_vis
            true_positives = torch.sum(is_correct & visibility_pred & evaluation_points, dim=[1, 2])
            gt_positives = torch.sum(visibility_gt & evaluation_points, dim=[1, 2])
            false_positives = ((~visibility_gt) & visibility_pred) | ((~within_dist) & visibility_pred)
            false_positives = torch.sum(false_positives & evaluation_points, dim=[1, 2])
            jaccard = true_positives / (gt_positives + false_positives)
            all_jaccard.append(jaccard)

        all_jaccard = torch.stack(all_jaccard, dim=1)
        avg_jaccard = torch.mean(all_jaccard, dim=1)

        all_frac_within = torch.stack(all_frac_within, dim=1)
        avg_frac_within = torch.mean(all_frac_within, dim=1)

        all_frac_within_invis = torch.stack(all_frac_within_invis, dim=1)
        avg_frac_within_invis = torch.mean(all_frac_within_invis, dim=1)

        all_frac_within_all = torch.stack(all_frac_within_all, dim=1)
        avg_frac_within_all = torch.mean(all_frac_within_all, dim=1)

        frac_within_1 = all_frac_within[:, 0]
        frac_within_2 = all_frac_within[:, 1]
        frac_within_4 = all_frac_within[:, 2]
        frac_within_8 = all_frac_within[:, 3]
        frac_within_16 = all_frac_within[:, 4]

        return (avg_jaccard,
                avg_frac_within,
                avg_frac_within_invis,
                avg_frac_within_all,
                occ_acc,
                frac_within_1,
                frac_within_2,
                frac_within_4,
                frac_within_8,
                frac_within_16)




class RLTL(nn.Module):
    def __init__(self, D=5):
        super().__init__()
        self.D = D

    def forward_single(self, tracks, ids):
        """
        RLTL of one clip.
        :param tracks: (N, T, C)
        :param ids: (N,)
        :return: mean over object ids of the Frobenius residual of the rank-D
                 approximation of each object's (T, N_object * C) trajectory matrix
        """
        D = self.D
        tracks = tracks.permute(1, 0, 2)  # (T, N, C)
        obj_ids = ids.unique()
        low_rankness = []
        for obj_id in obj_ids:
            mask = ids == obj_id
            t = tracks[:, mask].view(tracks.shape[0], -1)
            U, S, Vh = torch.linalg.svd(t, full_matrices=False)
            S = S[:D].diag()
            U = U[:, :D]
            Vh = Vh[:D, :]
            that = U @ S @ Vh
            low_rankness.append(torch.norm(t - that, p='fro'))
        return torch.stack(low_rankness).mean()

    def forward(self, tracks, ids):
        """
        :param tracks: (B, K, N, T, C)
        :param ids: (N)
        :return: forward_single averaged over the B * K trajectory sets
        """
        B, K, N, T, C = tracks.shape
        total_loss = 0.
        for b in range(B):
            for k in range(K):
                total_loss += self.forward_single(tracks[b, k], ids)
        return total_loss / (B * K)

class BestofK(nn.Module):
    def __init__(self):
        super().__init__()

    def difference_between_trajectories(self, tracks1, tracks2, vis):
        """Visibility-weighted squared distance of two trajectory sets (T, N, C),
        averaged over points; `vis` (T, N, 1) belongs to tracks1 and slot 0 always counts."""
        vis = vis.clone().float()
        vis[0, :, :] = 1.
        mse = torch.sum(((tracks1 - tracks2) ** 2).sum(dim=-1, keepdim=True) / vis.sum(dim=0, keepdim=True) * vis,
                        dim=0)
        mse = mse.mean()
        return mse

    def difference_between_trajectory_bundles(self, tracks1s, tracks2s, vis1s):
        # Preserve Boduljak et al.'s triangular/mirrored Best-of-K implementation
        # for comparison with their published results. Cross-set distances are not
        # symmetric in general; this known limitation is intentionally retained.
        # See footnote 1 of our paper.
        n1 = tracks1s.shape[0]
        n2 = tracks2s.shape[0]
        dist = torch.zeros(n1, n2, device=tracks1s.device)
        for i in range(n1):
            for j in range(i, n2):
                dist[i, j] = self.difference_between_trajectories(tracks1s[i], tracks2s[j], vis1s[i])
                dist[j, i] = dist[i, j]
        return dist

    def forward(self, tracks1, tracks2, vis1):
        """
        tracks1, tracks2: (B, K, T, N, C) two sets of K trajectory samples; validation
                          passes the reference futures first and the predictions second
        vis1:             (B, K, T, N, 1) visibility of tracks1, weighting each distance
        return:           mean over B of the smallest pair distance (see the bundle method)
        """
        if tracks1.shape != tracks2.shape or tracks1.ndim != 5:
            raise ValueError(f"tracks1 and tracks2 must have same shape (B,K,T,N,C). Got {tracks1.shape} vs {tracks2.shape}.")

        B = tracks1.shape[0]
        total_loss = 0.
        for b in range(B):
            dist = self.difference_between_trajectory_bundles(tracks1[b], tracks2[b], vis1[b])
            min_dist = torch.min(dist)
            total_loss += min_dist
        return (total_loss / B).to(tracks1)


def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-5):
    """Numpy implementation of the Frechet Distance.
    The Frechet distance between two multivariate Gaussians X_1 ~ N(mu_1, C_1)
    and X_2 ~ N(mu_2, C_2) is
            d^2 = ||mu_1 - mu_2||^2 + Tr(C_1 + C_2 - 2*sqrt(C_1*C_2)).

    Stable version by Dougal J. Sutherland.

    Params:
    -- mu1, sigma1: mean and covariance of the first feature set.
    -- mu2, sigma2: mean and covariance of the second feature set.
    The distance is symmetric in the two sets.

    Returns:
    --   : The Frechet Distance.
    """

    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)

    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)

    assert mu1.shape == mu2.shape, \
        'Training and test mean vectors have different lengths'
    assert sigma1.shape == sigma2.shape, \
        'Training and test covariances have different dimensions'

    diff = mu1 - mu2

    # Product might be almost singular
    offset = np.eye(sigma1.shape[0]) * eps
    covmean, _ = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset), disp=False)
    if not np.isfinite(covmean).all():
        msg = ('fid calculation produces singular product; '
               'adding %s to diagonal of cov estimates') % eps
        print(msg)
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    # Numerical error might give slight imaginary component
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError('Imaginary component {}'.format(m))
        covmean = covmean.real

    tr_covmean = np.trace(covmean)
    return (diff.dot(diff) + np.trace(sigma1)
            + np.trace(sigma2) - 2 * tr_covmean)

def calculate_activation_statistics(v):
    """Mean and covariance over samples of the features v (B, ...), flattened per sample."""
    B = v.shape[0]
    act = v.reshape(B, -1)
    mu = np.mean(act, axis=0)
    sigma = np.cov(act, rowvar=False)
    return mu, sigma

def calculate_fd_given_vectors(feat1, feat2):
    """Calculates the Frechet Distance of two set of vectors
    Params:
    -- feat1: The set of vectors from the first distribution
    -- feat2: The set of vectors from the second distribution

    Returns:
    -- fvmd_value: The Frechet distance between the two distributions
    """
    m1, s1 = calculate_activation_statistics(feat1)
    m2, s2 = calculate_activation_statistics(feat2)
    fvmd_value = calculate_frechet_distance(m1, s1, m2, s2)

    return fvmd_value

def cut_subcube(vectors: np.ndarray, cell_size: int = 5, cube_frames: int = 4):
    '''
    Cut the whole video sequence into subcubes
    Args:
        vectors (np.ndarray): (B, S, H, W, 2)
        cell_size (int): the height and width of the subcube
        cube_frames (int): the number of frames in a subcube

    Returns:
        vectors (np.ndarray): (B*MS*MH*MW, cube_frames, cell_size, cell_size, 2)
        MS (int): the number of subcubes in the time dimension
        MH (int): the number of subcubes in the height dimension
        MW (int): the number of subcubes in the width dimension
    '''
    B, S, H, W, _ = vectors.shape
    MH = H // cell_size
    MW = W // cell_size
    MS = S // cube_frames
    vectors = vectors[:, :MS * cube_frames, :MH * cell_size, :MW * cell_size, :]
    vectors = vectors.reshape(B, MS, cube_frames, MH, cell_size, MW, cell_size, 2)
    vectors = vectors.transpose(0, 1, 3, 5, 2, 4, 6, 7)
    vectors = (vectors.reshape(-1, cube_frames, cell_size, cell_size, 2))
    return vectors, MS, MH, MW

def count_subcube_hist(vector_cell: np.ndarray, angle_bins: int = 8, magnitude_bins: int = 256) -> np.ndarray:
    '''
    Count the magnitude-weighted angle histogram of each subcube
    Args:
        vector_cell (np.ndarray): (B, S, H, W, 2), one subcube per row
        angle_bins (int): the number of angle bins
        magnitude_bins (int): the number of magnitude bins

    Returns:
        HOG_hist (np.ndarray): (B, angle_bins)
    '''
    B,S,H,W,_ = vector_cell.shape
    HOG_hist = np.zeros((B, angle_bins))
    angle_list = np.arctan2(vector_cell[..., 0],vector_cell[..., 1])
    angle_bin_list = (angle_list + np.pi) // (2 * np.pi / angle_bins)
    angle_bin_list = np.clip(angle_bin_list, 0, angle_bins - 1).astype(np.int32)

    magnitude_list = np.linalg.norm(vector_cell, axis=-1)
    magnitude_list = np.clip(magnitude_list, 0, magnitude_bins - 1)
    magnitude_list = magnitude_list + 1
    magnitude_list = np.log2(magnitude_list)
    magnitude_list = np.clip(magnitude_list, 0, int(np.log2(magnitude_bins)))
    magnitude_list = np.ceil(magnitude_list)
    magnitude_list = magnitude_list / np.log2(magnitude_bins)

    Brange = np.arange(B)
    for s in range(S):
        for i in range(H):
            for j in range(W):
                HOG_hist[Brange, angle_bin_list[:, s,i,j]] += magnitude_list[:, s,i,j]

    return HOG_hist

def calc_hist_spatial(vectors: np.ndarray, cell_size: int = 5, angle_bins: int = 8, cube_frames: int = 4) -> np.ndarray:
    '''
    Calculate the histogram for the whole video sequence
    Args:
        vectors (np.ndarray): (B, S, H, W, 2)
        cell_size (int): the height and width of the subcube
        angle_bins (int): the number of angle bins
        cube_frames (int): the number of frames in a subcube

    Returns:
        histos (np.ndarray): (B, MS, MH, MW, angle_bins)
    '''
    B, S, H, W, C = vectors.shape
    vectors = vectors.reshape(B, S, H, W, 2)

    vectors, MS, MH, MW = cut_subcube(vectors, cell_size, cube_frames)
    histos = count_subcube_hist(vectors, angle_bins)
    histos = histos.reshape(B, MS, MH, MW, angle_bins)
    return histos

def to_feats(traj: np.ndarray, cell_size: int = 5, angle_bins: int = 8, cube_frames: int = 4):
    """FVMD features (B, 2 * MS * MH * MW * angle_bins) of dense trajectories traj (B, T, H, W, 2):
    the subcube histograms of velocity and acceleration, zero-padded to T slots."""
    B, T, H, W, C = traj.shape
    velo_traj = traj[:, 1:] - traj[:, :-1]
    acc_traj = velo_traj[:, 1:] - velo_traj[:, :-1]
    velo_traj = np.concatenate([np.zeros_like(velo_traj[:, :1]), velo_traj], axis=1)
    acc_traj = np.concatenate([np.zeros_like(acc_traj[:, :1]), np.zeros_like(acc_traj[:, :1]), acc_traj], axis=1)
    v_hist = calc_hist_spatial(velo_traj, cell_size, angle_bins, cube_frames).reshape(B, -1)
    a_hist = calc_hist_spatial(acc_traj, cell_size, angle_bins, cube_frames).reshape(B, -1)
    return np.concatenate((v_hist, a_hist), axis=1)


def fvmd(gen_traj, gt_traj, cell_size: int = 5, angle_bins: int = 8, cube_frames: int = 4):
    """Frechet Video Motion Distance between dense trajectory sets (B, T, H, W, 2)."""
    B, T, H, W, C = gen_traj.shape

    gt_hist = to_feats(gt_traj.cpu().numpy(), cell_size, angle_bins, cube_frames)
    gen_hist = to_feats(gen_traj.cpu().numpy(), cell_size, angle_bins, cube_frames)

    # Frechet distance between Gaussians fitted to the two feature sets.
    fvmd_value = calculate_fd_given_vectors(gt_hist, gen_hist)
    return torch.tensor(fvmd_value).to(gen_traj)
