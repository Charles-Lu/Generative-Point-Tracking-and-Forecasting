import pickle
import os
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms.v2 as transforms

import io
from PIL import Image
import glob
from datasets.common import build_demo_grid_coords

class TapvidDataset(Dataset):
    def __init__(
            self,
            data_dir,
            data_file="",
            image_size=(224, 224),
            seq_len=None,
            mode="val",
    ):
        super().__init__()

        assert mode in ["val", "viz"], "mode should be 'val' or 'viz' for TapvidDataset"

        self.mode = mode
        self.seq_len = seq_len
        self.demo_grid = False

        self.data = None
        self.file_paths = None
        self._total_len = 0
        self.sample_ids = None

        if "*" in data_file:
            data_paths = sorted(glob.glob(os.path.join(data_dir, data_file)))
            if len(data_paths) == 0:
                raise FileNotFoundError(f"No files matched pattern '{data_file}' under '{data_dir}'")

            if data_file.endswith(".npz"):
                self.file_paths = data_paths
                self._total_len = len(self.file_paths)
        else:
            data_path = os.path.join(data_dir, data_file)
            if data_path.endswith(".npz"):
                self.file_paths = [data_path]
                self._total_len = 1
            else:
                with open(data_path, 'rb') as file:
                    self.data = pickle.load(file)
                    if isinstance(self.data, dict):
                        self.sample_ids = list(self.data.keys())
                        self.data = list(self.data.values())
                self._total_len = len(self.data)

        self.image_size = image_size
        if self.sample_ids is None:
            self.sample_ids = [str(index) for index in range(self._total_len)]

        self.image_preprocess = transforms.Compose([
            transforms.ToDtype(torch.float16, scale=True),
            transforms.Resize((256, 256)),
            transforms.Resize(image_size),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self._validation_costs = {}

    def __len__(self):
        return self._total_len

    def _get_data_item(self, idx):
        if idx < 0:
            idx += self._total_len
        if idx < 0 or idx >= self._total_len:
            raise IndexError(f"Index {idx} out of range for dataset of size {self._total_len}")

        if self.file_paths is not None:
            sample_path = self.file_paths[idx]
            with np.load(sample_path, allow_pickle=False) as data:
                return {
                    "video": data["video"],
                    "points": data["points"],
                    "occluded": data["occluded"],
                }

        return self.data[idx]

    def _compute_validation_cost(self, num_frames, query_t, predict_by):
        if predict_by == "point":
            return int(np.sum(num_frames - query_t))
        if predict_by == "frame":
            return int(np.sum(num_frames - np.unique(query_t)))
        raise ValueError(f"Unknown predict_by mode: {predict_by}")

    def get_validation_costs(self, predict_by):
        if self.mode not in {"val"}:
            raise ValueError("Validation costs are only defined for validation datasets.")
        if predict_by in self._validation_costs:
            return self._validation_costs[predict_by]

        costs = []
        for idx in range(self._total_len):
            # Labels cover every video frame, so the video itself need not be read.
            if self.file_paths is not None:
                with np.load(self.file_paths[idx], allow_pickle=False) as data:
                    occluded = data["occluded"]
            else:
                occluded = self.data[idx]["occluded"]
            num_frames = occluded.shape[1]
            visibility = ~occluded
            # As in __getitem__ on the full clip (seq_len None), tracks never visible are left out.
            query_t = visibility[visibility.any(axis=1)].astype(np.int64).argmax(axis=1)
            costs.append(self._compute_validation_cost(num_frames, query_t, predict_by))

        self._validation_costs[predict_by] = costs
        return costs

    def __getitem__(self, idx):
        data = self._get_data_item(idx)
        video = data['video'][:self.seq_len]  # (T, H, W, C); None preserves tracking length.
        T = video.shape[0]

        if isinstance(video[0], bytes):
            # Some TAP-Vid files store frames as JPEG bytes rather than arrays.
            def decode(frame):
                byteio = io.BytesIO(frame)
                img = Image.open(byteio)
                return np.array(img)
            video = np.array([decode(frame) for frame in video])

        # Preprocess video frames
        video = torch.tensor(video).permute(0, 3, 1, 2)  # (T, C, H, W)
        video = self.image_preprocess(video)

        if self.demo_grid:
            # Use a demo grid of coordinates for visualization
            coords_2d = build_demo_grid_coords(32, device=video.device).unsqueeze(1).repeat(1, T, 1)  # (N, T, 2)
            # The grid fixes N (32 x 32), independent of the configured num_tracks.
            visibility = torch.ones((coords_2d.shape[0], T), dtype=torch.bool)  # All visible
            query_t = torch.zeros(coords_2d.shape[0], dtype=torch.int)  # All points at the sampled sequence start

        else:

            visibility = ~data['occluded'][:, :T]  # (N, T)
            coords_2d = data['points'][:, :T].copy()  # (N, T, 2)

            # convert to torch tensors
            coords_2d = torch.tensor(coords_2d, dtype=torch.float32)  # (N, T, 2)
            visibility = torch.tensor(visibility, dtype=torch.bool)  # (N, T)

            # Each track is queried at its first visible frame. A track without any
            # visible frame cannot be queried and is left out, as in TAP-Vid's
            # sample_queries_first (TAP-Vid Kinetics labels one track as occluded throughout).
            query_mask = visibility.any(dim=1)  # (N,)
            coords_2d = coords_2d[query_mask]
            visibility = visibility[query_mask]
            query_t = visibility.to(torch.int).argmax(dim=1)  # (N,)

        validity = torch.ones_like(visibility, dtype=torch.bool)

        return {
            'sample_id': self.sample_ids[idx],
            'video': video,
            'query_t': query_t,
            'coords_2d': coords_2d,
            'visibility': visibility.unsqueeze(-1),
            'validity': validity.unsqueeze(-1),
            # Occlusion labels remain valid when hidden positions are unannotated.
            'coordinate_validity': (validity if self.occluded_coords_annotated else validity & visibility).unsqueeze(-1),
            'seg_ids': None,
            'time_stamps': None,
        }


class DAVISDataset(TapvidDataset):
    occluded_coords_annotated = False

    def __init__(
        self,
        data_dir,
        image_size=(224, 224),
        seq_len=None,
        mode="val",
    ):
        super().__init__(
            data_dir,
            data_file='tapvid_davis.pkl',
            image_size=image_size,
            seq_len=seq_len,
            mode=mode,
        )

        if mode == "viz":
            self.demo_grid = True  # Visualization uses the 32 x 32 demo grid.

class KineticsDataset(TapvidDataset):
    occluded_coords_annotated = False

    def __init__(
        self,
        data_dir,
        image_size=(224, 224),
        seq_len=None,
        mode="val",
    ):
        super().__init__(
            data_dir,
            data_file='*.npz',
            image_size=image_size,
            seq_len=seq_len,
            mode=mode,
        )

        if mode == "viz":
            self.demo_grid = True  # Visualization uses the 32 x 32 demo grid.
