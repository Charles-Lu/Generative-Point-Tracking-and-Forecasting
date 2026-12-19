"""Deterministic views and replay metadata for validation and visualization."""

import json

from torch.utils.data import Dataset

from utils.evaluation_randomness import evaluation_rng


def record_evaluation_sample(sample, index, seed):
    """Attach the clip's replay metadata: dataset index, clip id, seed and frames."""
    time_stamps = sample["time_stamps"]
    sample["evaluation_seed"] = seed
    sample["evaluation_record"] = json.dumps({
        "index": index,
        "sample_id": sample.pop("sample_id"),
        "seed": seed,
        "num_frames": sample["video"].shape[-4],
        "frame_indices": time_stamps.tolist() if time_stamps is not None else None,
    })
    return sample


class FixedEvaluationDataset(Dataset):
    def __init__(self, dataset, seed):
        self.dataset = dataset
        self.seed = seed

    def __len__(self):
        return len(self.dataset)

    def get_validation_costs(self, predict_by):
        if hasattr(self.dataset, "get_validation_costs"):
            return self.dataset.get_validation_costs(predict_by)
        # Without cost estimates, treat each clip as one unit of work.
        return [1] * len(self.dataset)

    def __getitem__(self, index):
        seed = self.seed + index
        with evaluation_rng(seed):
            sample = self.dataset[index]
        return record_evaluation_sample(sample, index, seed)
