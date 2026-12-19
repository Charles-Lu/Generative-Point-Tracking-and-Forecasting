import torch
import torch.nn as nn
import torchvision.transforms.v2 as transforms
import numpy as np
from torch.utils.data import Dataset
import os
import warnings
import glob
from datasets.common import (
    apply_flip_augs,
    apply_photometric_augs,
    apply_spatial_augs,
    check_inframe,
    normalize_coords_2d_inplace,
    resize_coords_2d_inplace,
    sample_tracks_by_query_t,
)


class KubricDataset(Dataset):
    """Kubric MOVi clips with 2D point tracks.

    MOVi-A and MOVi-E panning clips are training data; the KubricForecasting
    and KubricForecastingOOD benchmarks are validation and visualization data.
    Coordinates stay raster xy pixels (first pixel center at 0.5) until the
    final normalization by the image width and height.
    """

    def __init__(
            self,
            data_dir,
            num_coords,
            image_size=(224, 224),
            seq_len=25,
            mode="train",
    ):
        super().__init__()

        assert mode in ["train", "val", "viz"]

        # True for training clips that get the loader's own augmentations
        # (set by KubricEPanningDataset); train.py then only normalizes them.
        self.loader_photometric_aug = False

        self.mode = mode
        self.seq_len = seq_len

        self.num_coords = num_coords
        self.image_size = image_size

        if self.mode == "train":
            self.image_preprocess = nn.Sequential(
                transforms.ToDtype(torch.float16, scale=True),
                transforms.Resize(self.image_size),
            )
        else:
            self.image_preprocess = transforms.Compose([
                transforms.ToDtype(torch.float16, scale=True),
                transforms.Resize(self.image_size),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

        self.seg_resize = transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.NEAREST)

        self.file_paths = []

    def __len__(self):
        return len(self.file_paths)


    def _get_movi_item(self, idx, paths):
        """
        Sample a training window of MOVi-A or MOVi-E panning clip `paths[idx]`.

        Returns video (seq_len + 1, C, H, W), query_t (num_coords,) of zeros,
        coords_2d (num_coords, seq_len + 1, 2) image-normalized, visibility and
        validity (num_coords, seq_len + 1, 1) and time_stamps (seq_len + 1,) of
        source frame indices. Slot 0 is the query frame.
        """
        # Load data
        data = np.load(paths[idx])
        video = data["video"]  # (T, H, W, C)
        coords_2d = data["coords_2d"]  # (N, T, 2)
        visibility = data["visibility"]  # (N, T)

        N, num_video_frames, _ = coords_2d.shape
        window_frames = self.seq_len

        start_idx = np.random.randint(
            0,
            num_video_frames - window_frames + 1,
        )
        indices = np.arange(start_idx, start_idx + window_frames)

        # Every point is queried at slot 0. The query frame, prepended as slot 0, is a
        # uniformly random frame of the whole video, which may lie anywhere relative to
        # the window.
        query_0 = np.random.randint(0, num_video_frames)
        indices = np.concatenate(([query_0], indices))
        output_seq_len = window_frames + 1

        video = video[indices]
        coords_2d = coords_2d[:, indices]
        visibility = visibility[:, indices]

        if self.loader_photometric_aug:
            rgbs = video.copy()  # (T, H, W, C)
            traj_2d = coords_2d.transpose(1, 0, 2).copy()  # (T, N, 2)
            vis = visibility.transpose(1, 0).copy()  # (T, N)

            rgbs, traj_2d, vis = apply_photometric_augs(
                rgbs,
                traj_2d,
                vis,
                photo_aug=self.photo_aug,
                eraser_aug_prob=self.eraser_aug_prob,
                eraser_bounds=self.eraser_bounds,
                eraser_max=self.eraser_max,
                color_aug_prob=0.25,
                blur_aug_prob=0.25,
            )
            rgbs, traj_2d = apply_spatial_augs(
                rgbs,
                traj_2d,
                vis,
                self.crop_size,
                pad_bounds=self.pad_bounds,
                resize_lim=self.resize_lim,
                resize_delta=self.resize_delta,
                max_crop_offset=self.max_crop_offset,
                content_ratio_range=(0.75, 4 / 3),
            )
            rgbs, traj_2d = apply_flip_augs(
                rgbs,
                traj_2d,
                h_flip_prob=self.h_flip_prob,
                v_flip_prob=self.v_flip_prob,
            )

            video = rgbs
            coords_2d = traj_2d.transpose(1, 0, 2)  # (N, T, 2)
            visibility = vis.transpose(1, 0)  # (N, T)
            # Cropping changes visibility, not coordinate supervision. Query
            # selection below sees the augmented slot-0 positions and labels.
            visibility &= check_inframe(coords_2d, self.image_size[1], self.image_size[0])

        # Preprocess video frame
        video = torch.tensor(video).permute(0, 3, 1, 2)  # (T, C, H, W)
        _, _,  input_h, input_w = video.shape
        video = self.image_preprocess(video)
        _, _, resized_h, resized_w = video.shape

        resize_coords_2d_inplace(
            coords_2d,
            input_w=input_w,
            input_h=input_h,
            output_w=resized_w,
            output_h=resized_h,
        )

        query_t = np.zeros(self.num_coords, dtype=int)
        final_coords_2d, final_visibility, final_validity, sample_error = sample_tracks_by_query_t(
            coords_2d=coords_2d,
            visibility=visibility,
            query_t=query_t,
            output_seq_len=output_seq_len,
            image_w=resized_w,
            image_h=resized_h,
        )

        if sample_error is not None:
            if sample_error["reason"] == "insufficient_visible_points":
                warnings.warn(
                    f"Not enough visible points in video {idx}. "
                    f"Requiring {sample_error['required']} points, but only "
                    f"{sample_error['available']} visible points. Resampling data."
                )
            else:
                warnings.warn(f"NaN detected in video {idx} in coords_2d. Resampling data.")
            return self._get_movi_item(np.random.randint(0, len(self.file_paths)), paths)

        # convert to torch tensors
        final_coords_2d = torch.tensor(final_coords_2d, dtype=torch.float32)  # (num_coords, seq_len + 1, 2)
        final_visibility = torch.tensor(final_visibility, dtype=torch.bool)  # (num_coords, seq_len + 1)
        final_validity = torch.tensor(final_validity, dtype=torch.bool)  # (num_coords, seq_len + 1)
        query_t = torch.tensor(query_t, dtype=torch.int)  # (num_coords,)

        normalize_coords_2d_inplace(final_coords_2d, image_w=resized_w, image_h=resized_h)

        return {
            'video': video,
            'query_t': query_t,
            'coords_2d': final_coords_2d,
            'visibility': final_visibility.unsqueeze(-1),  # (num_coords, seq_len + 1, 1)
            'validity': final_validity.unsqueeze(-1),
            'seg_ids': None,
            'time_stamps': torch.as_tensor(indices, dtype=torch.long),
        }

    def _get_forecasting_item(self, idx, paths):
        """
        Vectorized over keys for dense inputs:
          coords_2d: (T, 256, 256, 2)
          visibility: (T, 256, 256)
          segmentations: (T, 256, 256)
        Grid sampling: stride 8 from top-left -> 32x32 = 1024 points
        Returns:
          - video: (1, L, C, H, W)  [first rollout after the permutation]
          - seg_ids: (1, num_coords)  [segmentation ID at each query point in frame 0]
          - query_t: (K, num_coords), coords_2d: (K, num_coords, L, 2), visibility: (K, num_coords, L, 1)
        """
        # Load data
        flat_dict = np.load(paths[idx])
        multi_data = {}
        for key in flat_dict:
            outer, inner = key.split('_', 1)
            multi_data.setdefault(outer, {})[inner] = flat_dict[key]

        keys = sorted(list(multi_data.keys()))
        K = len(keys)

        # fixed grid: 256/8 = 32; 32*32 = 1024
        num_coords = 1024
        grid_y = np.arange(0, 256, 8)
        grid_x = np.arange(0, 256, 8)
        gy, gx = np.meshgrid(grid_y, grid_x, indexing='ij')  # (32,32)
        gy = gy.reshape(-1)  # (1024,)
        gx = gx.reshape(-1)  # (1024,)

        # Segmentations come from the first rollout in sorted order.
        seg_dense = multi_data[keys[0]]["segmentations"]  # (T, 256, 256)

        if self.id_mapping is not None:
            id_mapping = np.array(self.id_mapping[idx])
            seg_dense = id_mapping[seg_dense]

        # Determine indices once (shared length assumed)
        num_video_frames = seg_dense.shape[0]
        window_frames = self.seq_len

        start_idx = np.random.randint(
            0,
            num_video_frames - window_frames + 1,
        )
        indices = np.arange(start_idx, start_idx + window_frames)

        # Shuffle the rollouts; the video comes from the first one, matching the first reference future.
        perm = np.random.permutation(K)
        video = multi_data[keys[perm[0]]]["video"]  # (T, H, W, C)

        # Slice video & segmentation once
        video = video[indices]  # (L, H, W, C)
        seg_dense = seg_dense[indices]  # (L, 256, 256)

        # Preprocess shared video & seg
        video = torch.tensor(video).permute(0, 3, 1, 2)  # (L, C, H, W)
        segmentations = torch.tensor(seg_dense).unsqueeze(1)  # (L, 1, H, W)

        _, _, input_h, input_w = video.shape
        video = self.image_preprocess(video)
        segmentations = self.seg_resize(segmentations)
        _, _, resized_h, resized_w = video.shape

        # ----- Vectorize coords/visibility over all keys -----
        # Stack sliced coords (K, L, 256, 256, 2) and visibility (K, L, 256, 256) from all keys
        coords_stack = np.stack([multi_data[k]["coords_2d"][indices] for k in keys], axis=0).astype(np.float32)
        vis_stack = np.stack([multi_data[k]["visibility"][indices] for k in keys], axis=0)

        coords_stack = coords_stack[perm]
        vis_stack = vis_stack[perm]

        # Scale coords to resized frame size (broadcast over K,L,H,W)
        scale_x = float(resized_w) / float(input_w)
        scale_y = float(resized_h) / float(input_h)
        coords_stack[..., 0] *= scale_x
        coords_stack[..., 1] *= scale_y

        # Grid sample to per-point representation:
        # coords: (K, L, 256,256,2) -> (K, L, 1024, 2) -> (K, 1024, L, 2)
        coords_pts = coords_stack[:, :, gy, gx, :]  # (K, L, 1024, 2)
        coords_pts = np.transpose(coords_pts, (0, 2, 1, 3))  # (K, 1024, L, 2)

        # visibility: (K, L, 256,256) -> (K, L, 1024) -> (K, 1024, L)
        vis_pts = vis_stack[:, :, gy, gx]  # (K, L, 1024)
        vis_pts = np.transpose(vis_pts, (0, 2, 1))  # (K, 1024, L)

        # ----- query_t (shared across keys): every point is queried at the window start -----
        query_t_torch = torch.tensor(np.zeros(num_coords, dtype=int), dtype=torch.int)  # (num_coords,)

        final_coords_2d = coords_pts.astype(np.float32)
        final_visibility = vis_pts.astype(bool)

        # to torch
        final_coords_2d = torch.tensor(final_coords_2d, dtype=torch.float32)  # (K, N, L, 2)
        final_visibility = torch.tensor(final_visibility, dtype=torch.bool)  # (K, N, L)
        final_validity = torch.ones_like(final_visibility, dtype=torch.bool)
        query_t_full = query_t_torch.unsqueeze(0).repeat(K, 1)  # (K, N)

        # ----- seg_ids: segmentation ID at each query point -> (1, num_coords) -----
        # Query positions, taken from the first rollout after the permutation.
        query_coords = final_coords_2d[0, torch.arange(num_coords), query_t_torch]  # (N, 2)
        x = query_coords[..., 0]
        y = query_coords[..., 1]
        x_idx = torch.clamp(torch.round(x).to(torch.int), 0, resized_w - 1)
        y_idx = torch.clamp(torch.round(y).to(torch.int), 0, resized_h - 1)

        # Every point is queried at frame 0.
        query_seg_ids = segmentations[0, 0, y_idx, x_idx].view(-1).to(torch.int)  # (N,)

        # Pack outputs
        video_out = video.unsqueeze(0)  # (1, L, C, H, W)
        seg_ids_out = query_seg_ids.unsqueeze(0)  # (1, N)

        normalize_coords_2d_inplace(final_coords_2d, image_w=resized_w, image_h=resized_h)

        return {
            'video': video_out,  # (1, L, C, H, W)
            'query_t': query_t_full,  # (K, N)
            'coords_2d': final_coords_2d,  # (K, N, L, 2)
            'visibility': final_visibility.unsqueeze(-1),  # (K, N, L, 1)
            'validity': final_validity.unsqueeze(-1),
            'seg_ids': seg_ids_out,  # (1, N)
            'time_stamps': None,
        }


class KubricADataset(KubricDataset):
    def __init__(
            self,
            data_dir,
            num_coords,
            image_size=(224, 224),
            seq_len=25,
            mode="train",
    ):
        super().__init__(
            data_dir=data_dir,
            num_coords=num_coords,
            image_size=image_size,
            seq_len=seq_len,
            mode=mode,
        )

        if mode == "train":
            self.file_paths = sorted(glob.glob(os.path.join(data_dir, "movi_a", "train", "*.npz")))

    def __getitem__(self, idx):
        return self._get_movi_item(idx, self.file_paths)


class KubricForecastingDataset(KubricDataset):
    def __init__(
            self,
            data_dir,
            num_coords,
            image_size=(224, 224),
            seq_len=25,
            mode="train",
    ):
        super().__init__(
            data_dir=data_dir,
            num_coords=num_coords,
            image_size=image_size,
            seq_len=seq_len,
            mode=mode,
        )

        assert mode != "train", "KubricForecasting has no training split."
        assert num_coords == 1024, "For KubricForecasting, num_coords must be 1024."

        if mode == "val":
            self.file_paths = sorted(glob.glob(os.path.join(data_dir, "kubric_forecasting", "*val*.npz")))
            self.sample_ids = [f"kubric_forecasting/{os.path.basename(path)}" for path in self.file_paths]
            self.id_mapping = None
        else:
            self.file_paths = [
                os.path.join(data_dir, "kubric_forecasting", f"movi_a_rval_{index:06d}.npz")
                for index in (42, 45, 50, 52)
            ]
            # Visualization colours: for each of the four scenes, maps each object's
            # segmentation ID to a colour; value v selects tab20 colour v - 1, and 0 marks
            # the grey background.
            self.id_mapping = [
                [0, 18, 20, 15, 14, 9, 6, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 11, 20, 14, 17, 7, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 20, 11, 14, 17, 0, 0, 7, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 16, 18, 20, 14, 7, 10, 9, 5, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            ]

    def __getitem__(self, idx):
        sample = self._get_forecasting_item(idx, self.file_paths)
        if self.mode == "val":
            sample["sample_id"] = self.sample_ids[idx]
        return sample

class KubricForecastingOODDataset(KubricDataset):
    def __init__(
            self,
            data_dir,
            num_coords,
            image_size=(224, 224),
            seq_len=25,
            mode="train",
    ):
        super().__init__(
            data_dir=data_dir,
            num_coords=num_coords,
            image_size=image_size,
            seq_len=seq_len,
            mode=mode,
        )

        assert mode != "train", "KubricForecastingOOD has no training split."
        assert num_coords == 1024, "For KubricForecastingOOD, num_coords must be 1024."

        self.file_paths = sorted(glob.glob(os.path.join(data_dir, "kubric_forecasting_ood", "*ood*.npz")))
        self.id_mapping = None
        if mode == "val":
            self.sample_ids = [f"kubric_forecasting_ood/{os.path.basename(path)}" for path in self.file_paths]

    def __getitem__(self, idx):
        sample = self._get_forecasting_item(idx, self.file_paths)
        if self.mode == "val":
            sample["sample_id"] = self.sample_ids[idx]
        return sample


class KubricEPanningDataset(KubricDataset):
    def __init__(
            self,
            data_dir,
            num_coords,
            image_size=(224, 224),
            seq_len=25,
            mode="train",
    ):
        super().__init__(
            data_dir=data_dir,
            num_coords=num_coords,
            image_size=image_size,
            seq_len=seq_len,
            mode=mode,
        )

        self.loader_photometric_aug = mode == "train"
        if mode == "train":
            # Loader augmentations of datasets/common.py, in this order: eraser,
            # colour and blur; pad, resize and crop; horizontal and vertical flip.
            self.photo_aug = transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.25 / 3.14
            )
            self.eraser_aug_prob = 0.5
            self.eraser_bounds = [1, 50]
            self.eraser_max = 10
            self.pad_bounds = [0, 13]  # NumPy's upper bound is exclusive: 0 through 12 pixels.
            self.crop_size = image_size
            self.resize_lim = [0.75, 1.25]
            self.resize_delta = 0.05
            self.max_crop_offset = 30
            self.h_flip_prob = 0.5
            self.v_flip_prob = 0.5

            self.file_paths = sorted(glob.glob(os.path.join(data_dir, "movi_e_panning", "train", "*.npz")))

    def __getitem__(self, idx):
        return self._get_movi_item(idx, self.file_paths)

