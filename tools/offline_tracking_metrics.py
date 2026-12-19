"""Recompute TAP-Vid metrics and seed ensembles from exported tracking clips.

Run from any working directory, for example:
    python tools/offline_tracking_metrics.py \
        seed0/TAPVid_DAVIS_predictions seed1/TAPVid_DAVIS_predictions \
        --thresholds 0.5 0.8 --output offline_metrics.json

Metric keys use the first directory's <dataset>_predictions basename. JSON holds
threshold-to-metric mappings under single_runs (keyed by directory) and ensemble
(when at least two runs are supplied). Each metric is a mean of finite clip
values, as in validate_one_dataset; metrics with no finite clips are omitted.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.metrics import TAPVidMetrics, tracking_metric_output_keys


def load_predictions(directory):
    """Load one sampling run, keyed by the clip index in its original record."""
    predictions = {}
    for path in sorted(Path(directory).glob("*.npz")):
        with np.load(path, allow_pickle=False) as archive:
            prediction = dict(archive)
        index = json.loads(prediction["record"].item())["index"]
        if index in predictions:
            raise ValueError(f"Duplicate clip index {index} in {directory} ({path.name}).")
        predictions[index] = prediction
    if not predictions:
        raise ValueError(f"No prediction NPZ files in {directory}.")
    return predictions


def ensemble_predictions(runs):
    """Require the same reference cohort, then take coordinate medians and mean probabilities."""
    reference = runs[0]
    reference_fields = ("coords_gt", "visibility_gt", "validity", "coordinate_validity", "query_t")
    for run_number, run in enumerate(runs[1:], start=2):
        if run.keys() != reference.keys():
            raise ValueError(f"Run {run_number} has different record indices from run 1.")
        for index in reference:
            for field in reference_fields:
                if not np.array_equal(run[index][field], reference[index][field]):
                    raise ValueError(f"Run {run_number}, clip {index}: {field} differs from run 1.")

    ensemble = {}
    for index, prediction in reference.items():
        ensemble[index] = dict(prediction)
        ensemble[index]["coords_pred"] = np.median(
            np.stack([run[index]["coords_pred"] for run in runs]), axis=0,
        )
        ensemble[index]["visibility_prob"] = np.mean(
            np.stack([run[index]["visibility_prob"] for run in runs]), axis=0,
        )
    return ensemble


def compute_metrics(predictions, threshold, dataset_name):
    """Score each clip in its saved 256-pixel coordinates and average finite values."""
    metric = TAPVidMetrics()
    metric_keys = tracking_metric_output_keys(dataset_name)
    scalar_metrics = defaultdict(list)
    for index in sorted(predictions):
        prediction = predictions[index]
        values = metric(
            torch.from_numpy(prediction["coords_pred"])[None],
            torch.from_numpy(prediction["coords_gt"])[None],
            torch.from_numpy(prediction["visibility_prob"])[None, ..., None] >= threshold,
            torch.from_numpy(prediction["visibility_gt"])[None, ..., None],
            torch.from_numpy(prediction["query_t"])[None],
            validity=torch.from_numpy(prediction["validity"])[None, ..., None],
            coordinate_validity=torch.from_numpy(prediction["coordinate_validity"])[None, ..., None],
        )
        for key, value in zip(metric_keys, values):
            value = value.item()
            if np.isfinite(value):
                scalar_metrics[key].append(value)
    return {key: float(np.mean(values)) for key, values in scalar_metrics.items()}


def evaluate_predictions(predictions_dirs, thresholds):
    """Evaluate each seed and their ensemble, rejecting a mixed cohort before scoring."""
    runs = [load_predictions(directory) for directory in predictions_dirs]
    ensemble = ensemble_predictions(runs) if len(runs) > 1 else None
    dataset_name = Path(predictions_dirs[0]).name.removesuffix("_predictions")
    result = {
        "single_runs": {
            str(directory): {
                str(threshold): compute_metrics(run, threshold, dataset_name)
                for threshold in thresholds
            }
            for directory, run in zip(predictions_dirs, runs)
        },
    }
    if ensemble is not None:
        result["ensemble"] = {
            str(threshold): compute_metrics(ensemble, threshold, dataset_name)
            for threshold in thresholds
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions_dirs", nargs="+", type=Path, help="One <dataset>_predictions directory per seed.")
    parser.add_argument("--thresholds", nargs="+", type=float, required=True, help="Visibility probability thresholds.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON path.")
    args = parser.parse_args()
    result = evaluate_predictions(args.predictions_dirs, args.thresholds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
