import argparse
import glob
import os
import pickle
from pathlib import Path

import numpy as np


REQUIRED_KEYS = ("video", "points", "occluded")


def _load_shard(shard_path):
    with open(shard_path, "rb") as file:
        shard_data = pickle.load(file)
    if isinstance(shard_data, dict):
        shard_data = list(shard_data.values())
    if not isinstance(shard_data, list):
        raise TypeError(f"Shard '{shard_path}' must deserialize to list/dict, got {type(shard_data)}")
    return shard_data


def _validate_sample(sample, shard_name, sample_idx):
    if not isinstance(sample, dict):
        raise TypeError(f"{shard_name}[{sample_idx}] must be dict, got {type(sample)}")
    missing_keys = [key for key in REQUIRED_KEYS if key not in sample]
    if missing_keys:
        raise KeyError(f"{shard_name}[{sample_idx}] missing required keys: {missing_keys}")


def convert_dataset(input_dir, output_dir, overwrite=False):
    pkl_paths = sorted(glob.glob(os.path.join(input_dir, "*.pkl")))
    if len(pkl_paths) == 0:
        raise FileNotFoundError(f"No .pkl files found under '{input_dir}'")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    expected_outputs = []
    total_samples = 0
    written_samples = 0
    skipped_samples = 0

    for shard_path in pkl_paths:
        shard_name = Path(shard_path).name
        shard_stem = Path(shard_path).stem
        shard_data = _load_shard(shard_path)

        for sample_idx, sample in enumerate(shard_data):
            _validate_sample(sample, shard_name, sample_idx)

            npz_name = f"{shard_stem}_sample{sample_idx:04d}.npz"
            npz_path = output_path / npz_name
            expected_outputs.append(npz_path)
            total_samples += 1

            if npz_path.exists() and not overwrite:
                skipped_samples += 1
                continue

            np.savez(
                npz_path,
                video=sample["video"],
                points=sample["points"],
                occluded=sample["occluded"],
            )
            written_samples += 1

        print(f"Converted shard {shard_name}: {len(shard_data)} samples")

    if len(set(expected_outputs)) != len(expected_outputs):
        raise RuntimeError("Duplicate output filenames detected during conversion.")

    missing_outputs = [path for path in expected_outputs if not path.exists()]
    if missing_outputs:
        print(f"Missing output files after conversion: {len(missing_outputs)}")
        for missing_path in missing_outputs[:5]:
            print(f"  - {missing_path}")
        raise SystemExit(1)

    print("Conversion finished.")
    print(f"Input shards: {len(pkl_paths)}")
    print(f"Total samples: {total_samples}")
    print(f"Written samples: {written_samples}")
    print(f"Skipped samples: {skipped_samples}")
    print(f"Output directory: {output_path}")

    return total_samples


def parse_args():
    parser = argparse.ArgumentParser(description="Convert TAP-Vid Kinetics *.pkl shards to per-sample *.npz files.")
    parser.add_argument("--input-dir", type=str, required=True, help="Directory containing TAP-Vid Kinetics *.pkl shards.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to write *.npz samples. Defaults to --input-dir.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing *.npz files with the same output names.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    input_dir = args.input_dir
    output_dir = args.output_dir if args.output_dir is not None else args.input_dir
    convert_dataset(input_dir=input_dir, output_dir=output_dir, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
