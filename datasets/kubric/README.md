# Kubric data preparation

This directory converts the public Kubric data into the NPZ files that `datasets/kubric_dataset.py` reads. With `data.base_dir=/path/to/data`, the datasets read:

```text
/path/to/data/kubric/
├── movi_a/train/*.npz            KubricA              (forecasting and unified training; 9,703 files)
├── movi_e_panning/train/*.npz    KubricEPanning       (tracking and unified training; 9,725 files)
├── kubric_forecasting/*.npz      KubricForecasting    (forecasting benchmark, 16 in-distribution scenes)
└── kubric_forecasting_ood/*.npz  KubricForecastingOOD (forecasting benchmark, 16 out-of-distribution scenes)
```

## Preprocessing environment

The MOVi converter depends on TensorFlow and TensorFlow Graphics, which are not part of the training environment. Use a separate Python 3.9 environment:

```bash
conda create -n gen-points-kubric -c conda-forge --override-channels python=3.9 pip
conda activate gen-points-kubric
pip install -r datasets/kubric/requirements.txt
```

## MOVi-A and MOVi-E Panning

Both training sets are TensorFlow Datasets (TFDS) releases at 256 by 256 pixels. Place them under `/path/to/data/kubric_tfds/`: MOVi-A from Kubric's public bucket, and MOVi-E Panning, the panning MOVi-E release of the LocoTrack authors, from Hugging Face (about 273 GB). The downloads need `gsutil`, part of the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install), and the `hf` command of huggingface_hub 1.0 or later (`pip install -U "huggingface_hub>=1.0"`), installed separately.

```bash
mkdir -p /path/to/data/kubric_tfds/movi_a
gsutil -m cp -r gs://kubric-public/tfds/movi_a/256x256 /path/to/data/kubric_tfds/movi_a/
hf download hamacojr/LocoTrack-panning-MOVi-E --repo-type dataset --local-dir /path/to/data/kubric_tfds/movi_e_panning
```

Each then sits at `kubric_tfds/<name>/256x256/1.0.0/`. Convert the training split of each, from `datasets/kubric/` because the converter imports the local `dataset.py`:

```bash
cd datasets/kubric
python convert_movi.py --data_dir /path/to/data --dataset movi_a --split train --num_processes 8
python convert_movi.py --data_dir /path/to/data --dataset movi_e_panning --split train --num_processes 8
```

Each clip becomes `kubric/<name>/train/<index>.npz` with `video` (24, 256, 256, 3) uint8, `segmentations` (24, 256, 256, 1) uint8, `coords_2d` (32,768, 24, 2) float32 pixel positions (x, y) and `visibility` (32,768, 24) bool. Query points are sampled from a randomly offset grid of stride 2 (`track_points` in `dataset.py`).

## KubricForecasting and KubricForecastingOOD

KubricForecasting and KubricForecastingOOD come from the forecasting benchmark of [Boduljak et al.](https://github.com/gboduljak/what-happens-next) ("What Happens Next? Anticipating Future Motion by Generating Point Trajectories"), released on Hugging Face as `Gabrijel/what_happens_next_kubric_benchmark`. `convert_kubric_forecasting.py` lists the files to download (about 46 GB) and writes one NPZ per scene with the 64 rollouts of that scene; it runs in the training environment.
