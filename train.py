import copy
import datetime
import gc
import json
import math
import os
import re
import time
from collections import defaultdict

from omegaconf import OmegaConf
import hydra

import numpy as np
import torch
import torch.nn.functional as F
from models.gen_points_model import GenPointsModel
from datasets.datasets import construct_datasets, construct_dataloaders, accelerator_prepare_dataloaders
from torch.optim import AdamW
import torch.distributed as dist
from accelerate import Accelerator
from accelerate import DistributedDataParallelKwargs, InitProcessGroupKwargs
from accelerate.utils import GradientAccumulationPlugin, set_seed
import wandb
from tqdm import tqdm
from timm.scheduler import CosineLRScheduler
from utils.visualization import generate_2d_collate
from utils.lr_wd import param_groups_lr_weight_decay

import kornia.augmentation as aug
import torchvision.transforms.v2 as transforms

from utils.metrics import TAPVidMetrics, RLTL, BestofK, fvmd, MSE, tracking_metric_output_keys
from utils.evaluation_randomness import evaluation_rng
from utils.ema import update_ema
from utils.logger import MetricLogger


torch.backends.cudnn.benchmark = True
# Bfloat16 training attention dispatches to flash attention first; float32
# evaluation attention needs the memory-efficient kernel.
torch.backends.cuda.enable_flash_sdp(enabled=True)
torch.backends.cuda.enable_mem_efficient_sdp(enabled=True)
torch.backends.cuda.enable_math_sdp(enabled=False)
torch._dynamo.config.cache_size_limit = 36

# DINOv3 is loaded from its own pretrained checkpoint by build_model, so saved
# EMA weights omit it.
BACKBONE_PREFIX = "vision_encoder.vision_backbone."


def ema_weights(model_ema):
    """EMA state dict that a run saves as its inference weights."""
    return {key: value for key, value in model_ema.state_dict().items()
            if not key.startswith(BACKBONE_PREFIX)}


def load_ema_weights(model, path):
    """Load the EMA weights saved in a snapshot, best or training-state file.

    Only DINOv3 keys may be absent from the file; any other mismatch
    means the file belongs to a different model configuration.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint["model_ema"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    foreign = [key for key in missing if not key.startswith(BACKBONE_PREFIX)] + unexpected
    if foreign:
        raise KeyError(f"{path} does not match the model: {foreign[:10]}")


def save_atomically(obj, path):
    """Write through a temporary file so an interrupted save never leaves a truncated file."""
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def _update_best_performances(best_performances, metric_dict, save_criteria, epoch):
    """Update independent checkpoint criteria and return the strict improvements."""
    updated_criteria = []
    for criterion, mode in save_criteria.items():
        if criterion not in metric_dict:
            continue

        performance = float(metric_dict[criterion])
        previous = best_performances[criterion]["value"]
        is_best = (
            previous is None
            or (mode == "min" and performance < previous)
            or (mode == "max" and performance > previous)
        )
        if is_best:
            best_performances[criterion] = {
                "value": performance,
                "epoch": epoch,
            }
            updated_criteria.append(criterion)

    return updated_criteria


def _best_checkpoint_filename(criterion):
    normalized_name = re.sub(r"[^A-Za-z0-9]+", "_", criterion).strip("_")
    return f"best_{normalized_name}.pth"


def _all_gather_objects(local_object):
    """Gather a Python object from every rank."""
    if not dist.is_initialized():
        return [local_object]

    gathered_objects = [None] * dist.get_world_size()
    dist.all_gather_object(gathered_objects, local_object)
    return gathered_objects


def _broadcast_object_from_main(obj):
    """Broadcast a Python object from rank 0."""
    if not dist.is_initialized():
        return obj

    object_list = [obj if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(object_list, src=0)
    return object_list[0]


def _gather_scalar(accelerator, value):
    return accelerator.gather(value.detach().reshape(1))


def _compute_global_mean_from_sum_count(accelerator, value_sum, value_count):
    gathered_sum = _gather_scalar(accelerator, value_sum).sum()
    gathered_count = _gather_scalar(accelerator, value_count).sum()
    if gathered_count.item() == 0:
        return None
    return (gathered_sum / gathered_count).item()


def _accumulate_factorized_t_bucket_stats(accumulator, train_log_payload):
    factorized_num_points = train_log_payload["factorized_num_points"]
    if factorized_num_points is None:
        return

    bucket_count = train_log_payload["t_bucket_count"].detach().cpu().numpy().astype(np.float64, copy=False)
    if bucket_count.sum() == 0:
        return

    bucket_loss_sum = train_log_payload["t_bucket_loss_sum"].detach().cpu().numpy().astype(np.float64, copy=False)
    factorized_num_points = int(factorized_num_points)

    if factorized_num_points not in accumulator:
        accumulator[factorized_num_points] = {
            "loss_sum": np.zeros(10, dtype=np.float64),
            "count": np.zeros(10, dtype=np.float64),
        }

    accumulator[factorized_num_points]["loss_sum"] += bucket_loss_sum
    accumulator[factorized_num_points]["count"] += bucket_count


def _merge_factorized_t_bucket_stats(dst, src):
    for factorized_num_points, stats in src.items():
        if factorized_num_points not in dst:
            dst[factorized_num_points] = {
                "loss_sum": np.zeros(10, dtype=np.float64),
                "count": np.zeros(10, dtype=np.float64),
            }

        dst[factorized_num_points]["loss_sum"] += np.asarray(stats["loss_sum"], dtype=np.float64)
        dst[factorized_num_points]["count"] += np.asarray(stats["count"], dtype=np.float64)


def _build_factorized_t_bucket_chart(accumulator):
    xs = []
    ys = []
    keys = []
    bin_centers = [0.05 + 0.1 * idx for idx in range(10)]

    for factorized_num_points in sorted(accumulator):
        loss_sum = np.asarray(accumulator[factorized_num_points]["loss_sum"], dtype=np.float64)
        count = np.asarray(accumulator[factorized_num_points]["count"], dtype=np.float64)
        valid_bins = count > 0
        if not np.any(valid_bins):
            continue

        xs.append([bin_centers[idx] for idx in range(10) if valid_bins[idx]])
        ys.append((loss_sum[valid_bins] / count[valid_bins]).tolist())
        keys.append(f"N={factorized_num_points}")

    if not xs:
        return None

    return wandb.plot.line_series(
        xs=xs,
        ys=ys,
        keys=keys,
        title="2D Loss vs Flow Time t by Factorized Points",
        xname="flow time t",
    )


def _set_epoch_recursive(obj, epoch, visited=None):
    """Propagate epoch to nested samplers under Accelerate dataloader wrappers."""
    if visited is None:
        visited = set()
    if obj is None or id(obj) in visited:
        return
    visited.add(id(obj))

    if hasattr(obj, "set_epoch"):
        try:
            obj.set_epoch(epoch)
        except TypeError:
            pass

    for attr in ("sampler", "batch_sampler", "dataset", "base_dataloader"):
        _set_epoch_recursive(getattr(obj, attr, None), epoch, visited)


def _scale_2d_coords(coords_2d, target_image_size):
    """Clone and rescale xy coordinates from [0, 1] to target pixel size."""
    coords_2d = coords_2d.clone()
    coords_2d[..., 0] = coords_2d[..., 0] * target_image_size
    coords_2d[..., 1] = coords_2d[..., 1] * target_image_size
    return coords_2d


def _log_dataloader_settings_once(dataloaders_dict, accelerator):
    if not accelerator.is_main_process or getattr(_log_dataloader_settings_once, "_has_logged", False):
        return

    for mode, datasets in dataloaders_dict.items():
        for dataset_name, dataloader in datasets.items():
            print(
                "[DataLoader] mode=%s dataset=%s num_workers=%s persistent_workers=%s prefetch_factor=%s in_order=%s"
                % (
                    mode,
                    dataset_name,
                    dataloader.num_workers,
                    dataloader.persistent_workers,
                    dataloader.prefetch_factor,
                    dataloader.in_order,
                )
            )

    _log_dataloader_settings_once._has_logged = True


def _build_prepared_dataloaders(data_cfg, training_cfg, accelerator, predict_by, modes):
    """Build and prepare the dataloaders of `modes`, a subset of ("train", "val", "viz")."""
    datasets_dict = construct_datasets(data_cfg)
    dataloaders_dict = construct_dataloaders(
        {mode: datasets_dict[mode] for mode in modes},
        training_cfg,
        predict_by=predict_by,
        num_processes=accelerator.num_processes,
    )
    _log_dataloader_settings_once(dataloaders_dict, accelerator)
    return accelerator_prepare_dataloaders(dataloaders_dict, accelerator)


def _unpack_validation_repeat(data, repeat_idx):
    """
    Unpack one repeat from a validation batch.

    Supports both:
      - (B, K, ...) multi-repeat batches
      - (B, ...) single-repeat batches
    """
    videos_all = data["video"]
    query_t_all = data["query_t"]
    coords_2d_gt_all = data["coords_2d"]
    visibility_gt_all = data["visibility"]
    validity_gt_all = data["validity"]
    coordinate_validity_all = data.get("coordinate_validity", validity_gt_all)
    seg_ids_all = data["seg_ids"]

    if len(videos_all.shape) == 6:  # (B, K, T, C, H, W)
        return {
            "videos": videos_all[:, 0],
            "query_t": query_t_all[:, repeat_idx],
            "coords_2d_gt": coords_2d_gt_all[:, repeat_idx],
            "visibility_gt": visibility_gt_all[:, repeat_idx] if visibility_gt_all is not None else None,
            "validity_gt": validity_gt_all[:, repeat_idx],
            "coordinate_validity_gt": coordinate_validity_all[:, repeat_idx],
            "seg_ids": seg_ids_all[0, 0] if seg_ids_all is not None else None,
            "coords_2d_gt_all": coords_2d_gt_all,
            "visibility_gt_all": visibility_gt_all,
            "validity_gt_all": validity_gt_all,
        }

    return {
        "videos": videos_all,
        "query_t": query_t_all,
        "coords_2d_gt": coords_2d_gt_all,
        "visibility_gt": visibility_gt_all,
        "validity_gt": validity_gt_all,
        "coordinate_validity_gt": coordinate_validity_all,
        "seg_ids": seg_ids_all[0] if seg_ids_all is not None else None,
        "coords_2d_gt_all": coords_2d_gt_all,
        "visibility_gt_all": visibility_gt_all,
        "validity_gt_all": validity_gt_all,
    }


def _unpack_visualization_batch(data):
    """Unpack the first repeat for visualization batches."""
    if len(data["video"].shape) == 6:  # (B, K, T, C, H, W)
        return {
            "videos": data["video"][:, 0],
            "query_t": data["query_t"][:, 0],
            "coords_2d_gt": data["coords_2d"][:, 0],
            "visibility_gt": data["visibility"][:, 0] if data["visibility"] is not None else None,
            "validity_gt": data["validity"][:, 0],
            "seg_ids": data["seg_ids"][:, 0] if data["seg_ids"] is not None else None,
        }

    return {
        "videos": data["video"],
        "query_t": data["query_t"],
        "coords_2d_gt": data["coords_2d"],
        "visibility_gt": data["visibility"],
        "validity_gt": data["validity"],
        "seg_ids": data["seg_ids"] if data["seg_ids"] is not None else None,
    }


def train(model, model_ema, dataloaders, augmentation, optimizer, accelerator, epoch, training_cfg, datasets_cfg,
          normalization=None):
    model.train()
    metrics_logger = MetricLogger()
    grad_norm = None
    factorized_t_bucket_stats = {}

    num_batches = training_cfg.num_steps_per_epoch

    train_dataset_names = list(dataloaders.keys())
    train_sampling_weights = []
    for dataset_name in train_dataset_names:
        dataset_cfg = datasets_cfg[dataset_name]
        if "sampling_weight" not in dataset_cfg.modes.train:
            raise ValueError(f"Missing modes.train.sampling_weight for dataset '{dataset_name}'.")
        train_sampling_weights.append(float(dataset_cfg.modes.train.sampling_weight))

    train_sampling_weights_raw = np.asarray(train_sampling_weights, dtype=np.float64)
    train_sampling_probs = train_sampling_weights_raw / train_sampling_weights_raw.sum()

    if accelerator.is_main_process and not getattr(train, "_sampling_probs_logged", False):
        raw_weight_map = {name: float(weight) for name, weight in zip(train_dataset_names, train_sampling_weights_raw)}
        normalized_prob_map = {name: float(prob) for name, prob in zip(train_dataset_names, train_sampling_probs)}
        print(f"Train sampling weights (raw): {raw_weight_map}")
        print(f"Train sampling probs (normalized): {normalized_prob_map}")
        train._sampling_probs_logged = True

    dataloader_list = [dataloaders[dataset_name] for dataset_name in train_dataset_names]
    iterator_list = [iter(dataloader) for dataloader in dataloader_list]
    num_datasets = len(dataloader_list)

    end = time.time()
    for step in tqdm(range(num_batches), desc=f"Epoch {epoch + 1}", total=num_batches,
                     leave=True, disable=not accelerator.is_local_main_process):

        microstep = epoch * num_batches + step

        # All ranks train on the same dataset at each step: the main process
        # draws it from the global NumPy stream and broadcasts it.
        if dist.is_initialized():
            if accelerator.is_main_process:
                sampled_dataset_idx = int(np.random.choice(num_datasets, p=train_sampling_probs))
            else:
                sampled_dataset_idx = 0
            dataset_idx_tensor = torch.tensor([sampled_dataset_idx], device=accelerator.device, dtype=torch.long)
            dist.broadcast(dataset_idx_tensor, src=0)
            dataset_idx = int(dataset_idx_tensor.item())
        else:
            dataset_idx = int(np.random.choice(num_datasets, p=train_sampling_probs))
        try:
            data = next(iterator_list[dataset_idx])
        except StopIteration:
            iterator_list[dataset_idx] = iter(dataloader_list[dataset_idx])
            data = next(iterator_list[dataset_idx])

        dataset_name = train_dataset_names[dataset_idx]
        dataset_cfg = datasets_cfg[dataset_name]
        training_image_random_drop_start_t = dataset_cfg.conditioning.training_image_random_drop_start_t
        training_image_random_drop_end_t = dataset_cfg.conditioning.training_image_random_drop_end_t

        video = data["video"]
        query_t = data["query_t"]  # (B, N)
        coords_2d_gt = data["coords_2d"]
        visibility_gt = data["visibility"]
        validity_gt = data["validity"]

        data_end = time.time()

        if getattr(dataloader_list[dataset_idx].dataset, "loader_photometric_aug", False):
            video = normalization(video)
        else:
            video = augmentation(video)

        B, T, C, H, W = video.shape
        _, N, _, _ = coords_2d_gt.shape

        with accelerator.accumulate(model):

            loss, train_log_payload = model(
                video,
                query_t,
                coords_2d_gt,
                visibility_gt,
                validity=validity_gt,
                sampling=False,
                time_stamps=data["time_stamps"],
                factorize_points=training_cfg.factorize_points,
                training_image_random_drop_start_t=training_image_random_drop_start_t,
                training_image_random_drop_end_t=training_image_random_drop_end_t
            )

            accelerator.backward(loss)
            if accelerator.sync_gradients:
                grad_norm = accelerator.clip_grad_norm_(model.parameters(), training_cfg.optimizer.grad_clip)
                if not torch.isfinite(grad_norm):
                    if accelerator.is_main_process:
                        print(f"[nonfinite grad_norm={grad_norm.item()}] — skipping optimizer.step()")
                    optimizer.zero_grad(set_to_none=True)
                    if getattr(accelerator, "scaler", None) is not None:
                        accelerator.scaler.update()
                    continue  # skip step safely
            optimizer.step()
            optimizer.zero_grad()

            if accelerator.sync_gradients:
                update_ema(model, model_ema, rate=training_cfg.ema_rate)

        loss_value = accelerator.gather(loss.detach()).mean().item()
        loss_2d_value = _compute_global_mean_from_sum_count(
            accelerator,
            train_log_payload["loss_2d_sum"],
            train_log_payload["loss_2d_count"],
        )
        vis_loss_raw_value = _compute_global_mean_from_sum_count(
            accelerator,
            train_log_payload["vis_loss_raw_sum"],
            train_log_payload["vis_loss_raw_count"],
        )
        metrics_logger.log({"Loss": loss_value})
        if loss_2d_value is not None:
            metrics_logger.log({"2D Loss": loss_2d_value})
        if vis_loss_raw_value is not None:
            metrics_logger.log({"Vis Loss Raw": vis_loss_raw_value})
        metrics_logger.log({"Training Time": time.time() - end})
        metrics_logger.log({"Data Time": data_end - end})
        _accumulate_factorized_t_bucket_stats(factorized_t_bucket_stats, train_log_payload)

        end = time.time()

        if accelerator.is_main_process:
            step_log_dict = {
                "Train/Loss (Step)": loss_value,
                "Train/Step Time (Step)": metrics_logger.get_last("Training Time"),
                "Train/Data Time (Step)": metrics_logger.get_last("Data Time"),
            }
            if loss_2d_value is not None:
                step_log_dict["Train/2D Loss (Step)"] = loss_2d_value
            if vis_loss_raw_value is not None:
                step_log_dict["Train/Vis Loss Raw (Step)"] = vis_loss_raw_value

            accelerator.get_tracker("wandb").log(step_log_dict, step=microstep)
            if grad_norm is not None:
                accelerator.get_tracker("wandb").log({"Train/Gradient Norm (Step)": grad_norm}, step=None, commit=False)

        if step == num_batches - 1:  # to manually control the number of steps per epoch
            break

    gathered_factorized_t_bucket_stats = _all_gather_objects(factorized_t_bucket_stats)
    if accelerator.is_main_process:
        epoch_log_dict = {"Train/Loss (Epoch)": metrics_logger.get_mean("Loss")}
        if "2D Loss" in metrics_logger.dict:
            epoch_log_dict["Train/2D Loss (Epoch)"] = metrics_logger.get_mean("2D Loss")
        if "Vis Loss Raw" in metrics_logger.dict:
            epoch_log_dict["Train/Vis Loss Raw (Epoch)"] = metrics_logger.get_mean("Vis Loss Raw")

        merged_factorized_t_bucket_stats = {}
        for rank_stats in gathered_factorized_t_bucket_stats:
            _merge_factorized_t_bucket_stats(merged_factorized_t_bucket_stats, rank_stats)

        factorized_t_bucket_chart = _build_factorized_t_bucket_chart(merged_factorized_t_bucket_stats)
        if factorized_t_bucket_chart is not None:
            epoch_log_dict["Train/2D Loss vs Flow Time t by Factorized Points (Epoch)"] = factorized_t_bucket_chart

        accelerator.get_tracker("wandb").log(epoch_log_dict, step=None, commit=False)
        print(f"Epoch {epoch + 1}/{training_cfg.num_epochs}, Average Loss: %.4f, Average Time: %.4f, Average Data Time: %.4f" %
              (metrics_logger.get_mean("Loss"), metrics_logger.get_mean("Training Time"), metrics_logger.get_mean("Data Time")))


def validate_one_dataset(model, dataloader, metrics, accelerator, dataset_cfg, evaluation_cfg,
                         examples_path=None, predictions_dir=None):
    """
    Run validation on one dataset and return aggregated metric means.

    With `examples_path`, the main process also writes the
    per-example records of a fixed evaluation cohort (`evaluation_seed`) there as
    JSON, sorted by dataset index; tracking and Kubric prediction records carry
    each clip's metrics.
    With `predictions_dir`, each rank also saves its tracking clips' metric inputs
    and visibility probabilities, or its Kubric prediction clips' samples and
    reference futures, as NPZ files indexed by the evaluation record.
    """
    model.eval()
    eval_model = accelerator.unwrap_model(model)
    eval_model.eval()

    eval_image_size = 256

    dataset_name = dataset_cfg.name

    repeats = dataset_cfg.modes.val.repeats
    task = dataset_cfg.modes.val.task
    use_support_points = dataset_cfg.modes.val.use_support_points
    sampling_image_drop_start_t = dataset_cfg.modes.val.sampling_image_drop_start_t
    window_size = dataset_cfg.conditioning.window_size
    visibility_threshold = dataset_cfg.conditioning.visibility_threshold

    fvmd_cfg = evaluation_cfg.fvmd
    scalar_metrics_local = defaultdict(list)
    evaluation_records_local = []
    tracking_metric_keys = tracking_metric_output_keys(dataset_name)
    if predictions_dir is not None:
        os.makedirs(predictions_dir, exist_ok=True)

    batch_sampler = getattr(dataloader, "batch_sampler", None)
    old_even_batches = None
    if batch_sampler is not None and hasattr(batch_sampler, "even_batches"):
        old_even_batches = batch_sampler.even_batches
        batch_sampler.even_batches = False

    try:
        progress_bar = tqdm(dataloader, total=len(dataloader),
                            leave=True, disable=not accelerator.is_local_main_process)

        with torch.no_grad():
            for step, data in enumerate(progress_bar):
                # Forecasting has many plausible futures, so each clip is evaluated on a
                # set of forecasts: KubricForecasting gives 64 simulated futures from the
                # same first frame, and FVMD and Best-of-K compare them with 64 forecasts
                # drawn by the model. Each forecast is one repeat (modes.val.repeats;
                # tracking uses one). The repeats of a clip share the video and every
                # point's query frame, so they are sampled as consecutive, independent
                # point groups (GenPointsModel.sample) rather than one call per repeat.
                # CUDA attention kernels allow at most 65,535 sequences per call (temporal
                # attention runs one sequence per point), and 32,768 points already filled
                # 44 GB of an L40S in bfloat16, so the repeats are split into the fewest
                # equal calls of at most evaluation.points_per_call points (16,384: four
                # calls of 16 repeats for KubricForecasting). With an evaluation_seed,
                # call c draws from seed + c * 1000000, so the split changes the draws.
                repeat_batches = [_unpack_validation_repeat(data, repeat_idx) for repeat_idx in range(repeats)]
                last_repeat = repeat_batches[-1]
                num_calls = math.ceil(repeats * last_repeat["coords_2d_gt"].shape[1] / evaluation_cfg.points_per_call)
                repeats_per_call = math.ceil(repeats / num_calls)

                coords_2d_pred_calls = []
                visibility_prob_calls = []
                for call_idx, start in enumerate(range(0, repeats, repeats_per_call)):
                    call_batches = repeat_batches[start:start + repeats_per_call]

                    def stacked(key):  # (B=1, N, ...) per repeat of this call -> (B=1, len(call_batches) * N, ...)
                        values = [batch[key] for batch in call_batches]
                        return None if values[0] is None else torch.cat(values, dim=1)

                    seed = (
                        data["evaluation_seed"].item() + call_idx * 1000000
                        if "evaluation_seed" in data else None
                    )
                    with evaluation_rng(seed, last_repeat["videos"].device):
                        coords_2d_pred_call, visibility_prob_call = eval_model(
                            last_repeat["videos"],
                            stacked("query_t"),
                            stacked("coords_2d_gt"),
                            stacked("visibility_gt"),
                            validity=stacked("validity_gt"),
                            sampling=True,
                            use_support_points=use_support_points,
                            sampling_image_drop_start_t=sampling_image_drop_start_t,
                            window_size=window_size,
                            point_groups=len(call_batches),
                            predict_by=dataset_cfg.modes.val.get("predict_by"),
                        )
                    coords_2d_pred_calls.append(coords_2d_pred_call.unflatten(1, (len(call_batches), -1)))
                    visibility_prob_calls.append(visibility_prob_call.unflatten(1, (len(call_batches), -1)))

                coords_2d_pred_repeats = torch.cat(coords_2d_pred_calls, dim=1)  # (B=1, K, N, T, 2)
                coords_2d_pred = coords_2d_pred_repeats[:, -1]
                visibility_prob = visibility_prob_calls[-1][:, -1]
                visibility_pred = visibility_prob >= visibility_threshold

                query_t = last_repeat["query_t"]
                coords_2d_gt = last_repeat["coords_2d_gt"]
                coords_2d_gt_all = last_repeat["coords_2d_gt_all"]
                visibility_gt = last_repeat["visibility_gt"]
                visibility_gt_all = last_repeat["visibility_gt_all"]
                validity_gt = last_repeat["validity_gt"]
                coordinate_validity_gt = last_repeat["coordinate_validity_gt"]
                seg_ids = last_repeat["seg_ids"]

                coords_2d_pred_repeats = _scale_2d_coords(coords_2d_pred_repeats, eval_image_size)
                coords_2d_pred = _scale_2d_coords(coords_2d_pred, eval_image_size)
                coords_2d_gt_all = _scale_2d_coords(coords_2d_gt_all, eval_image_size)
                coords_2d_gt = _scale_2d_coords(coords_2d_gt, eval_image_size)

                _, K, N, T, _ = coords_2d_pred_repeats.shape

                if task == "prediction":
                    diversity_2d = (
                        coords_2d_pred_repeats.var(dim=1, unbiased=False).sum(dim=-1).mean()
                        if repeats > 1 else torch.tensor(0.0, device=coords_2d_pred_repeats.device)
                    )

                    best_of_k_2d = metrics["BestofK"](
                        coords_2d_gt_all.permute(0, 1, 3, 2, 4),  # (B, K, T, N, 2)
                        coords_2d_pred_repeats.permute(0, 1, 3, 2, 4),  # (B, K, T, N, 2)
                        visibility_gt_all.permute(0, 1, 3, 2, 4)  # (B, K, T, N, 1)
                    )

                    fvmd_pred = coords_2d_pred_repeats.squeeze(0).permute(0, 2, 1, 3).reshape(K, T, 32, 32, 2)
                    fvmd_gt = coords_2d_gt_all.squeeze(0).permute(0, 2, 1, 3).reshape(K, T, 32, 32, 2)
                    fvmd_value = metrics["FVMD"](
                        fvmd_pred, fvmd_gt, cell_size=fvmd_cfg.cell_size, cube_frames=fvmd_cfg.cube_frames,
                    )

                    rltl_2d = (
                        metrics["RLTL"](coords_2d_pred_repeats, seg_ids)
                        if seg_ids is not None else torch.tensor(0.0, device=coords_2d_pred_repeats.device)
                    )

                if task == "tracking":
                    mse_2d = metrics["MSE"](
                        coords_2d_pred,
                        coords_2d_gt,
                        mask=(coords_2d_gt[..., 0] > 0)
                             & (coords_2d_gt[..., 0] < eval_image_size)
                             & (coords_2d_gt[..., 1] > 0)
                             & (coords_2d_gt[..., 1] < eval_image_size)
                             & validity_gt.squeeze(-1).to(torch.bool)
                             & coordinate_validity_gt.squeeze(-1).to(torch.bool)
                             & (torch.arange(T, device=query_t.device) >= query_t.unsqueeze(-1))
                    )

                    scalar_metrics_local[dataset_name + "/MSE"].append(mse_2d.item())
                    tracking_metric_values = metrics["TAPVid"](
                        coords_2d_pred,
                        coords_2d_gt,
                        visibility_pred,
                        visibility_gt,
                        query_t,
                        validity=validity_gt,
                        coordinate_validity=coordinate_validity_gt,
                    )
                    for target_key, metric_values in zip(tracking_metric_keys, tracking_metric_values):
                        values = metric_values.detach().cpu().tolist()
                        scalar_metrics_local[target_key].extend(
                            value for value in values if np.isfinite(value)
                        )
                if task == "tracking" and "evaluation_record" in data:
                    record_json = data["evaluation_record"][0]
                    record = json.loads(record_json)
                    if predictions_dir is not None:
                        # These are the query-only tensors supplied to TAPVidMetrics above,
                        # with the batch/channel axes removed and coordinates in 256-pixel units.
                        np.savez_compressed(
                            os.path.join(predictions_dir, f"{record['index']:05d}.npz"),
                            coords_pred=coords_2d_pred[0].float().cpu().numpy(),
                            coords_gt=coords_2d_gt[0].float().cpu().numpy(),
                            visibility_prob=visibility_prob[0, ..., 0].float().cpu().numpy(),
                            visibility_gt=visibility_gt[0, ..., 0].bool().cpu().numpy(),
                            validity=validity_gt[0, ..., 0].bool().cpu().numpy(),
                            coordinate_validity=coordinate_validity_gt[0, ..., 0].bool().cpu().numpy(),
                            query_t=query_t[0].long().cpu().numpy(),
                            record=record_json,
                        )
                    # Validation batches hold one clip. A non-finite value (for example,
                    # no occluded point for the invisible-point accuracy) is left out of
                    # the dataset mean above and stored as null.
                    record["metrics"] = {}
                    for target_key, metric_values in zip(tracking_metric_keys, tracking_metric_values):
                        value = metric_values.item()
                        record["metrics"][target_key[len(dataset_name) + 1:]] = value if np.isfinite(value) else None
                    evaluation_records_local.append(record)

                if task == "prediction":
                    scalar_metrics_local[dataset_name + "/Diversity"].append(diversity_2d.item())
                    scalar_metrics_local[dataset_name + "/BestofK"].append(best_of_k_2d.item())
                    scalar_metrics_local[dataset_name + "/FVMD"].append(fvmd_value.item())
                    scalar_metrics_local[dataset_name + "/RLTL"].append(rltl_2d.item())
                    if "evaluation_record" in data:
                        record = json.loads(data["evaluation_record"][0])
                        if predictions_dir is not None:
                            # All samples and all reference futures of the clip, (K, N, T, 2) in
                            # 256-pixel units, as consumed by Best-of-K and FVMD above.
                            np.savez_compressed(
                                os.path.join(predictions_dir, f"{record['index']:05d}.npz"),
                                coords_pred=coords_2d_pred_repeats[0].float().cpu().numpy(),
                                coords_gt=coords_2d_gt_all[0].float().cpu().numpy(),
                                visibility_gt=visibility_gt_all[0, ..., 0].bool().cpu().numpy(),
                                record=data["evaluation_record"][0],
                            )
                        record["metrics"] = {
                            "Diversity": diversity_2d.item(),
                            "BestofK": best_of_k_2d.item(),
                            "FVMD": fvmd_value.item(),
                            "RLTL": rltl_2d.item(),
                        }
                        record["metrics"] = {
                            key: value if np.isfinite(value) else None
                            for key, value in record["metrics"].items()
                        }
                        evaluation_records_local.append(record)
    finally:
        if old_even_batches is not None:
            batch_sampler.even_batches = old_even_batches

    gathered_scalar_metrics = _all_gather_objects(dict(scalar_metrics_local))
    gathered_evaluation_records = _all_gather_objects(evaluation_records_local)

    metric_dict = None

    if accelerator.is_main_process:
        merged_scalar_metrics = defaultdict(list)
        for scalar_payload in gathered_scalar_metrics:
            for key, values in scalar_payload.items():
                merged_scalar_metrics[key].extend(values)

        metric_dict = {
            key: float(np.mean(values))
            for key, values in merged_scalar_metrics.items()
            if len(values) > 0
        }

        records = sorted(
            (record for rank_records in gathered_evaluation_records for record in rank_records),
            key=lambda record: record["index"],
        )
        if examples_path is not None:
            with open(examples_path, "w") as f:
                json.dump(records, f, indent=1)


        # Display task-specific names while preserving checkpoint-selection keys.
        metric_namespace = dataset_cfg.logging.get("metric_namespace", dataset_name)
        logged_metrics = {
            metric_namespace + key[len(dataset_name):]: value
            for key, value in metric_dict.items()
        }
        accelerator.get_tracker("wandb").log(logged_metrics, step=None, commit=False)

    metric_dict = _broadcast_object_from_main(metric_dict)
    accelerator.wait_for_everyone()
    return metric_dict


def visualize_one_dataset(model, dataloader, accelerator, dataset_cfg, output_dir, num_viz_samples=None):
    """Sample and visualize the first clips of one dataset: save the predicted coordinates
    and collated videos in `output_dir`, replacing those of an earlier visualization, and
    log the videos to W&B."""
    model.eval()
    eval_model = accelerator.unwrap_model(model)
    eval_model.eval()
    viz_image_size = 448

    data_dict = defaultdict(list)

    dataset_name = dataset_cfg.name

    repeats = dataset_cfg.modes.viz.repeats - 1  # already have one pred, so -1
    num_samples = num_viz_samples if num_viz_samples is not None else accelerator.num_processes
    num_visualization_steps = (num_samples + accelerator.num_processes - 1) // accelerator.num_processes
    plot_background = dataset_cfg.modes.viz.plot_background
    use_support_points = dataset_cfg.modes.viz.use_support_points

    sampling_image_drop_start_t = dataset_cfg.modes.viz.sampling_image_drop_start_t
    window_size = dataset_cfg.conditioning.window_size
    visibility_threshold = dataset_cfg.conditioning.visibility_threshold

    with torch.no_grad():
        for step, data in enumerate(dataloader):
            batch = _unpack_visualization_batch(data)
            videos = batch["videos"]
            query_t = batch["query_t"]
            coords_2d_gt = batch["coords_2d_gt"]
            visibility_gt = batch["visibility_gt"]
            validity_gt = batch["validity_gt"]
            seg_ids = batch["seg_ids"]

            videos_upsampled = F.interpolate(
                videos.squeeze(0).cpu(),
                (viz_image_size, viz_image_size),
                mode="bilinear",
                align_corners=False
            )
            videos_upsampled = videos_upsampled.unsqueeze(0)

            coords_2d_pred_repeats = []
            visibility_pred_repeats = []
            for repeat_idx in range(repeats + 1):
                seed = (
                    data["evaluation_seed"].item() + repeat_idx * 1000000
                    if "evaluation_seed" in data else None
                )
                with evaluation_rng(seed, videos.device):
                    _coords_2d_pred, _visibility_prob = eval_model(
                        videos,
                        query_t,
                        coords_2d_gt,
                        visibility_gt,
                        validity=validity_gt,
                        sampling=True,
                        use_support_points=use_support_points,
                        sampling_image_drop_start_t=sampling_image_drop_start_t,
                        window_size=window_size,
                    )
                _visibility_pred = _visibility_prob >= visibility_threshold
                if repeat_idx == 0:
                    coords_2d_pred, visibility_pred = _coords_2d_pred, _visibility_pred
                else:
                    coords_2d_pred_repeats.append(_coords_2d_pred.cpu())
                    visibility_pred_repeats.append(_visibility_pred.cpu())

            if repeats > 0:
                coords_2d_pred_repeats = torch.stack(coords_2d_pred_repeats, dim=0)  # (R, 1, N, T, 2)
                visibility_pred_repeats = torch.stack(visibility_pred_repeats, dim=0)  # (R, 1, N, T, 1)

            # --------------------------- post-processing -----------------------

            coords_2d_gt_scaled = _scale_2d_coords(coords_2d_gt, viz_image_size)
            coords_2d_pred = _scale_2d_coords(coords_2d_pred, viz_image_size)

            if repeats > 0:
                coords_2d_pred_repeats = _scale_2d_coords(coords_2d_pred_repeats, viz_image_size)

            accelerator.wait_for_everyone()

            if visibility_gt is None:
                visibility_gt = torch.ones_like(visibility_pred)
            if validity_gt is None:
                validity_gt = torch.ones_like(visibility_gt, dtype=torch.bool)

            sample_dict = {
                "videos_upsampled": videos_upsampled.squeeze(0).cpu().numpy(),  # (T, C, 448, 448)
                "query_t": query_t.squeeze(0).cpu().numpy(),  # (N,)
                "visibility_gt": visibility_gt.squeeze(0).cpu().numpy(),  # (N, T, 1)
                "validity_gt": validity_gt.squeeze(0).cpu().numpy(),  # (N, T, 1)
                "visibility_pred": visibility_pred.squeeze(0).cpu().numpy(),  # (N, T, 1)
                "visibility_pred_repeats": visibility_pred_repeats.squeeze(1).cpu().numpy() if repeats > 0 else None,  # (R, N, T, 1)
                "seg_ids": seg_ids[0].cpu().numpy() if seg_ids is not None else None  # (N,)
            }

            sample_dict.update({
                "coords_2d_gt": coords_2d_gt_scaled.squeeze(0).cpu().numpy(),
                "coords_2d_pred": coords_2d_pred.squeeze(0).cpu().numpy(),
                "coords_2d_pred_repeats": coords_2d_pred_repeats.squeeze(1).cpu().numpy() if repeats > 0 else None,
            })

            # ------------------------------------------------------------------
            # gather **objects** (works with variable shapes or even None)
            # ------------------------------------------------------------------
            # every rank contributes its sample_dict

            samples_across_ranks = _all_gather_objects(sample_dict)  # also works in a single process

            # ------------------------------------------------------------------
            # rank-0 merges the per-rank dicts into data_dict exactly once
            # ------------------------------------------------------------------
            if accelerator.is_main_process:
                for s in samples_across_ranks:
                    for k, v in s.items():
                        data_dict[k].append(v)  # v is already a NumPy array

            # ------------------------------------------------------------------
            # stop once we have gathered enough loader steps to cover num_samples
            # ------------------------------------------------------------------
            if step + 1 >= num_visualization_steps:
                break

        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            try:
                for key in data_dict:
                    data_dict[key] = data_dict[key][:num_samples]

                samples_per_page = 4
                total_samples = len(data_dict["videos_upsampled"])
                dataset_slug = dataset_name.replace("/", "_")
                is_forecasting = sampling_image_drop_start_t < data_dict["videos_upsampled"][0].shape[0]
                video_namespace = (
                    f"Forecast/{dataset_name}/ctx{sampling_image_drop_start_t}"
                    if is_forecasting else f"Tracking/{dataset_name}"
                )
                os.makedirs(output_dir, exist_ok=True)
                traj_dict = {}
                for sample_idx, coords_2d_pred in enumerate(data_dict["coords_2d_pred"]):
                    sample_repeats = [coords_2d_pred]
                    visibility_repeats = [data_dict["visibility_pred"][sample_idx]]
                    if repeats > 0:
                        sample_repeats.extend(list(data_dict["coords_2d_pred_repeats"][sample_idx]))
                        visibility_repeats.extend(list(data_dict["visibility_pred_repeats"][sample_idx]))
                    traj_dict[f"sample_{sample_idx:04d}"] = {
                        "coords_2d": np.stack(sample_repeats, axis=0),
                        "visibility": np.stack(visibility_repeats, axis=0),
                    }
                np.save(
                    os.path.join(output_dir, f"{dataset_slug}_coords_2d_pred.npy"),
                    traj_dict,
                )
                page_starts = [0] if total_samples <= samples_per_page else list(range(0, total_samples, samples_per_page))

                for page_idx, start in enumerate(page_starts):
                    if total_samples <= samples_per_page:
                        page_data_dict = data_dict
                        log_key = video_namespace + "/2D Trajectories"
                        file_name = f"{dataset_slug}.mp4"
                    else:
                        end = min(start + samples_per_page, total_samples)
                        page_data_dict = {
                            key: values[start:end]
                            for key, values in data_dict.items()
                        }
                        log_key = video_namespace + f"/2D Trajectories Page {page_idx + 1:02d}"
                        file_name = f"{dataset_slug}_page_{page_idx + 1:02d}.mp4"

                    video_collate_path = generate_2d_collate(
                        videos_list=page_data_dict["videos_upsampled"],
                        points_2d_gt_list=page_data_dict["coords_2d_gt"],
                        points_2d_pred_list=page_data_dict["coords_2d_pred"],
                        points_2d_pred_repeats_list=page_data_dict["coords_2d_pred_repeats"] if repeats > 0 else None,
                        points_seg_id_list=page_data_dict["seg_ids"] if seg_ids is not None else None,
                        points_visibility_gt_list=page_data_dict["visibility_gt"],
                        points_validity_gt_list=page_data_dict["validity_gt"],
                        points_visibility_pred_list=page_data_dict["visibility_pred"],
                        points_visibility_pred_repeats_list=page_data_dict["visibility_pred_repeats"] if repeats > 0 else None,
                        points_query_t_list=page_data_dict["query_t"],
                        pred_plot_background=plot_background,
                        save_path=output_dir,
                        file_name=file_name,
                    )
                    accelerator.get_tracker("wandb").log({
                        log_key: wandb.Video(video_collate_path, format="mp4")
                    }, step=None, commit=False)
            except Exception as e:
                print("Error in visualization:", e)
    accelerator.wait_for_everyone()


def evaluate(eval_model, dataloaders_dict, metrics, accelerator, cfg, epoch, run_eval, run_viz):
    """Validate, then visualize, every dataset due at `epoch`; return the merged metrics.

    A dataset is due when `epoch` is a multiple of both the global minimum
    frequency and its own frequency, so evaluation-only runs (epoch 0) cover all
    datasets. Metric keys carry their dataset name; the dict is empty when no
    validation was due.
    """
    val_jobs, viz_jobs = [], []
    if run_eval and epoch % cfg.logging.min_freq_eval == 0:
        val_jobs = [(name, loader) for name, loader in dataloaders_dict["val"].items()
                    if epoch % cfg.data.datasets[name].logging.freq_eval == 0]
    if run_viz and epoch % cfg.logging.min_freq_viz == 0:
        viz_jobs = [(name, loader) for name, loader in dataloaders_dict["viz"].items()
                    if epoch % cfg.data.datasets[name].logging.freq_viz == 0]

    metric_dict = {}
    for dataset_name, dataloader in val_jobs:
        if accelerator.is_main_process:
            print("Validating %s..." % dataset_name)
        dataset_cfg = cfg.data.datasets[dataset_name]
        _set_epoch_recursive(dataloader, epoch)
        # Evaluation-only runs keep the per-example records of fixed cohorts beside metrics.json.
        examples_path = (
            os.path.join(cfg.logging.save_path, f"{dataset_cfg.name}_examples.json")
            if cfg.training.eval_only else None
        )
        predictions_dir = (
            os.path.join(cfg.logging.save_path, f"{dataset_cfg.name}_predictions")
            if cfg.training.eval_only else None
        )
        metric_dict.update(validate_one_dataset(
            eval_model, dataloader, metrics, accelerator, dataset_cfg, cfg.evaluation,
            examples_path=examples_path,
            predictions_dir=predictions_dir,
        ))
    for dataset_name, dataloader in viz_jobs:
        if accelerator.is_main_process:
            print("Visualizing %s..." % dataset_name)
        visualize_one_dataset(
            eval_model, dataloader, accelerator, cfg.data.datasets[dataset_name],
            os.path.join(cfg.logging.save_path, "visualizations"),
            num_viz_samples=cfg.logging.num_viz_samples,
        )

    if val_jobs or viz_jobs:
        accelerator.wait_for_everyone()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return metric_dict


def build_model(cfg):
    """Construct the configured model."""
    return GenPointsModel(vision_backbone_code_dir=cfg.model.vision_encoder.backbone.code_dir,
                   vision_backbone_weights_path=cfg.model.vision_encoder.backbone.weights_path,
                   num_decoder_blocks=cfg.model.decoder.num_decoder_blocks,
                   decoder_dim=cfg.model.decoder.dim,
                   decoder_heads=cfg.model.decoder.heads,
                   tracking_stride=cfg.model.context.tracking_stride,
                   forecasting_stride=cfg.model.context.forecasting_stride,
                   query_rope_max_gap=cfg.model.context.query_rope_max_gap,
                   query_rope_augmentation_prob=cfg.model.context.query_rope_augmentation_prob,
                   image_size=cfg.data.image_size,
                   compile_vision=cfg.model.vision_encoder.compile,
                   predictor_training_time_distribution=cfg.model.predictor.training_time_distribution,
                   predictor_sampling_steps=cfg.model.predictor.sampling_steps,
                   predictor_tracking_context_noise=cfg.model.predictor.tracking_context_noise,
                   predictor_forecasting_context_noise=cfg.model.predictor.forecasting_context_noise,
                   predictor_t_randomness=cfg.model.predictor.t_randomness,
                   predict_by=cfg.model.predictor.predict_by,
                   num_coords=cfg.data.default_num_tracks,
                   loss_visibility_weight=cfg.model.loss.visibility_weight,
                   upsample=cfg.model.vision_encoder.upsample,
                   use_qknorm=cfg.model.decoder.use_qknorm,
                   use_rope2d=cfg.model.decoder.use_rope2d,
                   )


@hydra.main(version_base=None, config_path="configs", config_name="default")
def main(cfg):
    inference_only = cfg.training.eval_only or cfg.training.viz_only
    run_eval = cfg.training.eval_only or not inference_only
    run_viz = cfg.training.viz_only or not inference_only

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    process_group_kwargs = InitProcessGroupKwargs(timeout=datetime.timedelta(seconds=18000))
    accelerator = Accelerator(
        # Mixed loaders can end independently of the manually sized epoch.
        # Its microbatch budget is an exact multiple of the accumulation count.
        gradient_accumulation_plugin=GradientAccumulationPlugin(
            num_steps=cfg.training.gradient_accumulation_steps,
            sync_with_dataloader=False,
        ),
        mixed_precision=cfg.training.mixed_precision,
        log_with="wandb",
        kwargs_handlers=[process_group_kwargs, ddp_kwargs],
    )
    set_seed(0, device_specific=True)

    # Ranks start within seconds of each other; the main process's timestamp gives
    # every rank the same run directory (evaluation-only prediction exports are
    # written by every rank).
    timestamp = _broadcast_object_from_main(datetime.datetime.now().strftime("%y%m%d%H%M%S"))
    run_name = f"{cfg.logging.name}_{timestamp}"
    cfg.logging.save_path = os.path.join(cfg.logging.save_path, run_name)

    # Keep persisted step counts in optimizer-update units. The train() contract
    # uses microbatches.
    training_cfg = copy.deepcopy(cfg.training)
    training_cfg.num_steps_per_epoch *= training_cfg.gradient_accumulation_steps
    cfg.data.image_size = tuple(cfg.data.image_size)

    if accelerator.is_main_process:
        # wandb_mode "disabled" turns every W&B call below into a no-op.
        accelerator.init_trackers(
            project_name=cfg.logging.wandb_project,
            config=OmegaConf.to_container(cfg, resolve=True),
            init_kwargs={"wandb": {
                "entity": cfg.logging.wandb_entity,
                "mode": cfg.logging.wandb_mode,
                "name": cfg.logging.name,
                "dir": cfg.logging.wandb_path,
                "save_code": True,
            }},
        )
        os.makedirs(cfg.logging.save_path, exist_ok=True)
        OmegaConf.save(cfg, os.path.join(cfg.logging.save_path, "config.yaml"))
        # Save this run's code to W&B.
        wandb.run.log_code(os.path.dirname(os.path.abspath(__file__)))

    model = build_model(cfg)
    metrics = {
        "MSE": MSE(),
        "TAPVid": TAPVidMetrics(),
        "RLTL": RLTL(5),
        "BestofK": BestofK(),
        "FVMD": fvmd
    }

    if inference_only:
        # Evaluation needs only the saved EMA weights: no optimizer, EMA copy or training state.
        model.requires_grad_(False)
        load_ema_weights(model, cfg.training.load_path)
        if accelerator.is_main_process:
            print(f"EMA weights loaded from {cfg.training.load_path}")
        model = accelerator.prepare(model)
        # Training loaders are not built, so evaluation needs no training data.
        dataloaders_dict = _build_prepared_dataloaders(
            cfg.data, cfg.training, accelerator, predict_by=cfg.model.predictor.predict_by,
            modes=("val", "viz"),
        )
        metric_dict = evaluate(model, dataloaders_dict, metrics, accelerator, cfg, 0, run_eval, run_viz)
        if accelerator.is_main_process:
            # Report results without depending on W&B.
            print(json.dumps(metric_dict, indent=1, sort_keys=True))
            with open(os.path.join(cfg.logging.save_path, "metrics.json"), "w") as f:
                json.dump(metric_dict, f, indent=1, sort_keys=True)
            accelerator.end_training()
        return

    model_ema = copy.deepcopy(model)
    for p in model_ema.parameters():
        p.requires_grad_(False)
        p.detach_()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model_ema.to(device)

    param_groups = param_groups_lr_weight_decay(model,
                                                base_lr=cfg.training.optimizer.lr,
                                                weight_decay=cfg.training.optimizer.weight_decay)
    optimizer = AdamW(param_groups, lr=cfg.training.optimizer.lr, betas=(0.9, 0.95))

    model, model_ema, optimizer = accelerator.prepare(model, model_ema, optimizer)
    # The EMA model is not synchronized by DDP. Initialize it from the synchronized
    # raw model before restoring a checkpoint, whose saved EMA must take priority.
    accelerator.unwrap_model(model_ema).load_state_dict(
        accelerator.unwrap_model(model).state_dict()
    )

    if accelerator.is_main_process:
        os.makedirs(os.path.join(cfg.logging.save_path, "snapshots"), exist_ok=True)
        wandb.watch(model, log="all", log_freq=300 * cfg.training.gradient_accumulation_steps)
        print(OmegaConf.to_yaml(cfg))
        print(model)

    lr_scheduler = CosineLRScheduler(
        optimizer,
        t_initial=cfg.training.num_epochs,
        lr_min=cfg.training.optimizer.min_lr,
        warmup_t=cfg.training.num_warmup_epochs,
        warmup_lr_init=1e-7,
        warmup_prefix=True,
        t_in_epochs=True,
    )

    normalization = aug.VideoSequential(
        transforms.ToDtype(torch.float32, scale=True),
        aug.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        data_format="BTCHW",
        same_on_frame=True,
    )
    # Training batches whose loader already applies photometric augmentation are
    # only normalized; all other training batches get this augmentation.
    # Validation datasets normalize their own videos.
    augmentation = aug.container.VideoSequential(
        transforms.ToDtype(torch.float32, scale=True),
        aug.ColorJitter(0.2, 0.2, 0.2, 0.25 / 3.14, p=0.25),
        aug.RandomGaussianBlur((9, 9), (0.1, 2.0), p=0.25, border_type="replicate"),
        aug.RandomGrayscale(p=0.25),
        aug.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        data_format="BTCHW",
        same_on_frame=True
    )

    save_criteria = OmegaConf.to_container(
        cfg.training.save_criteria,
        resolve=True,
    )
    for criterion, mode in save_criteria.items():
        if mode not in {"min", "max"}:
            raise ValueError(f"Invalid save mode '{mode}' for criterion '{criterion}'")

    best_performances = {
        criterion: {"value": None, "epoch": None}
        for criterion in save_criteria
    }
    start_epoch = 0

    if cfg.training.load_path is not None:
        # Resume from a training_state.pth written by save_training_state below.
        ckpt = torch.load(cfg.training.load_path, map_location="cpu", weights_only=False)
        if ckpt["save_criteria"] != save_criteria:
            # Best-so-far values are only meaningful for the criteria that produced them.
            raise ValueError("Checkpoint save criteria do not match the current training configuration.")
        accelerator.unwrap_model(model).load_state_dict(ckpt["model"])
        accelerator.unwrap_model(model_ema).load_state_dict(ckpt["model_ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        lr_scheduler.load_state_dict(ckpt["lr_scheduler"])
        best_performances = ckpt["best_performances"]
        start_epoch = ckpt["epoch"] + 1
        # Release CPU checkpoint tensors before starting data-loader processes.
        del ckpt
        if accelerator.is_main_process:
            print(f"Training state loaded; resuming from epoch {start_epoch}")

    def save_training_state(epoch):
        """Everything needed to resume after `epoch` (zero-based), overwritten in place."""
        save_atomically({
            "epoch": epoch,
            "model": accelerator.unwrap_model(model).state_dict(),
            "model_ema": accelerator.unwrap_model(model_ema).state_dict(),
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict(),
            "save_criteria": save_criteria,
            "best_performances": best_performances,
        }, os.path.join(cfg.logging.save_path, "training_state.pth"))

    dataloaders_dict = _build_prepared_dataloaders(
        cfg.data, cfg.training, accelerator, predict_by=cfg.model.predictor.predict_by,
        modes=("train", "val", "viz"),
    )

    for epoch in range(start_epoch, cfg.training.num_epochs):
        accelerator.get_tracker("wandb").log(
            {"Train/Learning Rate": optimizer.param_groups[0]["lr"]},
            step=None,
            commit=False
        )
        train(model, model_ema, dataloaders_dict["train"], augmentation, optimizer,
              accelerator, epoch, training_cfg, cfg.data.datasets, normalization=normalization)
        lr_scheduler.step(epoch + 1)

        if epoch == 0 and not cfg.logging.eval_first_epoch:
            continue

        metric_dict = evaluate(model_ema, dataloaders_dict, metrics, accelerator, cfg, epoch, run_eval, run_viz)
        updated_criteria = _update_best_performances(best_performances, metric_dict, save_criteria, epoch)

        if accelerator.is_main_process:
            if metric_dict:
                # An immutable EMA snapshot at every validation epoch, named by the
                # optimizer updates completed, so any evaluated point can be selected later.
                optimizer_updates = (epoch + 1) * cfg.training.num_steps_per_epoch
                snapshot = {
                    "epoch": epoch,
                    "optimizer_updates": optimizer_updates,
                    "metrics": metric_dict,
                    "model_ema": ema_weights(accelerator.unwrap_model(model_ema)),
                }
                save_atomically(snapshot, os.path.join(
                    cfg.logging.save_path, "snapshots", f"ema_{optimizer_updates:07d}.pth"))
                for criterion in updated_criteria:
                    save_atomically(snapshot, os.path.join(cfg.logging.save_path, _best_checkpoint_filename(criterion)))
            if epoch % cfg.logging.freq_save == 0:
                save_training_state(epoch)
        accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        save_training_state(cfg.training.num_epochs - 1)
        accelerator.end_training()


if __name__ == "__main__":
    main()
