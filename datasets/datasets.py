import os
import torch

from torch.utils.data._utils.collate import default_collate

from datasets.samplers import BalancedValidationSampler
from datasets.fixed_evaluation import FixedEvaluationDataset
from datasets.tapvid_dataset import DAVISDataset, KineticsDataset
from datasets.kubric_dataset import KubricADataset, KubricEPanningDataset, KubricForecastingDataset, KubricForecastingOODDataset


DATASET_REGISTRY = {
    "TAPVid_DAVIS": DAVISDataset,
    "TAPVid_Kinetics": KineticsDataset,
    "KubricA": KubricADataset,
    "KubricEPanning": KubricEPanningDataset,
    "KubricForecasting": KubricForecastingDataset,
    "KubricForecastingOOD": KubricForecastingOODDataset,
}


def construct_datasets(data_cfg):
    """Create per-mode dataset instances from config."""
    datasets_dict = {
        "train": {},
        "val": {},
        "viz": {}
    }
    base_dir = data_cfg['base_dir']
    datasets_cfg = data_cfg['datasets']
    image_size = data_cfg['image_size']

    for dataset_name, dataset_cfg in datasets_cfg.items():
        dataset_subname = dataset_cfg['subname']
        dataset_dir = os.path.join(base_dir, dataset_cfg['dir'])

        dataset_class = DATASET_REGISTRY.get(dataset_subname)
        if dataset_class is None:
            valid_names = ", ".join(sorted(DATASET_REGISTRY.keys()))
            raise ValueError(f"Unknown dataset subname '{dataset_subname}'. Valid options: {valid_names}")

        for mode, mode_cfg in dataset_cfg['modes'].items():
            assert mode in ["train", "val", "viz"], f"Unknown mode: {mode}"
            # TAP-Vid uses every queryable track and sets no num_tracks.
            mode_kwargs = {"num_coords": mode_cfg["num_tracks"]} if "num_tracks" in mode_cfg else {}
            dataset = dataset_class(
                data_dir=dataset_dir,
                image_size=image_size,
                seq_len=mode_cfg['seq_len'],
                mode=mode,
                **mode_kwargs,
            )
            if mode != "train" and mode_cfg.get("evaluation_seed") is not None:
                dataset = FixedEvaluationDataset(dataset, mode_cfg["evaluation_seed"])
            dataset.validation_predict_by = mode_cfg.get("predict_by")
            datasets_dict[mode][dataset_name] = dataset

    return datasets_dict


def construct_dataloaders(datasets_dict, training_cfg, predict_by, num_processes):
    """Create dataloaders for each dataset split."""
    dataloaders_dict = {
        "train": {},
        "val": {},
        "viz": {}
    }


    for mode, datasets in datasets_dict.items():
        for dataset_name, dataset in datasets.items():
            if mode == "train":
                num_workers = training_cfg["num_workers"]
                persistent_workers = True
                prefetch_factor = 4
                in_order = False
            else:
                num_workers = 1
                persistent_workers = True
                prefetch_factor = 2
                in_order = True

            sampler = None
            shuffle = True
            if mode == "val":
                validation_predict_by = dataset.validation_predict_by or predict_by
                if hasattr(dataset, "get_validation_costs"):
                    sampler = BalancedValidationSampler(
                        costs=dataset.get_validation_costs(validation_predict_by),
                        num_replicas=max(1, int(num_processes)),
                        batch_size=training_cfg["batch_size"],
                    )
                    shuffle = False

            dataloader_kwargs = {
                "dataset": dataset,
                "batch_size": training_cfg["batch_size"],
                "shuffle": shuffle,
                "num_workers": num_workers,
                "pin_memory": True,
                "drop_last": (mode == "train"),
                "persistent_workers": persistent_workers if num_workers > 0 else False,
                "in_order": in_order,
                "collate_fn": custom_collate_fn,
                "prefetch_factor": prefetch_factor
            }
            if sampler is not None:
                dataloader_kwargs["sampler"] = sampler

            dataloader = torch.utils.data.DataLoader(**dataloader_kwargs)
            dataloaders_dict[mode][dataset_name] = dataloader

    return dataloaders_dict


def accelerator_prepare_dataloaders(dataloaders_dict, accelerator):
    """Apply `accelerator.prepare` to each dataloader."""
    for mode, datasets in dataloaders_dict.items():
        for dataset_name, dataloader in datasets.items():
            dataloaders_dict[mode][dataset_name] = accelerator.prepare(dataloader)
    return dataloaders_dict


def custom_collate_fn(batch):
    """
    Collate a batch of sample dicts while preserving optional fields.

    If any sample value is `None` for a key, the collated value for that key is
    also `None`. Otherwise values are collated via `default_collate`.
    """
    keys = batch[0].keys()

    collated_batch = {}
    for key in keys:
        values = [sample[key] for sample in batch]

        if any(v is None for v in values):
            collated_batch[key] = None
        else:
            collated_batch[key] = default_collate(values)

    return collated_batch
