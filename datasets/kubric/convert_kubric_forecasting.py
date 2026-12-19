"""Convert the forecasting benchmark of Boduljak et al. into KubricForecasting and KubricForecastingOOD files.

Source: the Hugging Face dataset `Gabrijel/what_happens_next_kubric_benchmark`
of "What Happens Next? Anticipating Future Motion by Generating Point
Trajectories" (Boduljak, Karazija, Laina, Rupprecht and Vedaldi). It holds 16
in-distribution scenes (`movi_a_rval_*`) and 16 out-of-distribution scenes
(`movi_a_rood_*`), each simulated 64 times from the same initial frame with different
initial velocities. Download the files this script reads (about 46 GB) with the
Hugging Face CLI of huggingface_hub 1.0 or later, which accepts repeated --include:

    hf download Gabrijel/what_happens_next_kubric_benchmark --repo-type dataset \
        --include "*_[0-9][0-9].png" --include "*_mask.png" --include "*_00_tracks.npz" \
        --local-dir /path/to/what_happens_next_kubric_benchmark

then convert:

    python datasets/kubric/convert_kubric_forecasting.py \
        --source_dir /path/to/what_happens_next_kubric_benchmark \
        --output_dir /path/to/data/kubric

This writes one uncompressed NPZ per scene, `kubric_forecasting/movi_a_rval_<scene>.npz`
(KubricForecasting) and `kubric_forecasting_ood/movi_a_rood_<scene>.npz` (KubricForecastingOOD). For the
source rollout k + 1 of a scene it stores:

    {k}_video          (24, 256, 256, 3) uint8    RGB frames
    {k}_segmentations  (24, 256, 256) uint8       object IDs of the source masks, 0 for background
    {k}_coords_2d      (24, 256, 256, 2) float32  pixel position (x, y) in every frame of the
                                                  track that starts at each pixel of frame 0
    {k}_visibility     (24, 256, 256) bool        True where that track is visible
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


NUM_ROLLOUTS = 64
NUM_FRAMES = 24
# Source split name -> output directory read by the dataset class.
SPLITS = {"rval": "kubric_forecasting", "rood": "kubric_forecasting_ood"}


def convert_scene(train_dir, split, scene):
    """Arrays of all rollouts of one scene, in the stored key order."""
    arrays = {}
    for k in range(NUM_ROLLOUTS):
        rollout = f"{scene}-{k + 1:06d}"
        stem = train_dir / f"movi_a_{split}_{rollout}" / rollout
        tracks = np.load(f"{stem}_00_tracks.npz")
        arrays[f"{k}_video"] = np.stack([np.array(Image.open(f"{stem}_{t:02d}.png")) for t in range(NUM_FRAMES)])
        arrays[f"{k}_segmentations"] = np.stack(
            [np.array(Image.open(f"{stem}_{t:02d}_mask.png")) for t in range(NUM_FRAMES)]
        )
        arrays[f"{k}_coords_2d"] = tracks["tracks"]
        # The source's `vis` array is True where a track is occluded (about a tenth of them).
        arrays[f"{k}_visibility"] = ~tracks["vis"]
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source_dir", type=Path, required=True, help="Local copy of the Hugging Face dataset.")
    parser.add_argument("--output_dir", type=Path, required=True, help="The kubric directory of the data root, which also holds the training data.")
    args = parser.parse_args()

    train_dir = args.source_dir / "256x256" / "train"
    for split, output_name in SPLITS.items():
        # Rollout directories are named movi_a_<split>_<scene>-<rollout>, e.g.
        # movi_a_rval_movi_a_rval_000042-000001 for rollout 1 of scene movi_a_rval_000042.
        prefix = f"movi_a_{split}_"
        scenes = sorted({path.name.removeprefix(prefix).rsplit("-", 1)[0] for path in train_dir.glob(f"{prefix}*")})
        output_dir = args.output_dir / output_name
        output_dir.mkdir(parents=True, exist_ok=True)
        for scene in scenes:
            np.savez(output_dir / f"{scene}.npz", **convert_scene(train_dir, split, scene))
            print(f"wrote {output_dir / scene}.npz", flush=True)


if __name__ == "__main__":
    main()
