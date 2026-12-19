# Generative Point Tracking and Forecasting
We propose a unified model for point tracking and point forecasting: a causal, video-conditioned flow matching model that predicts where points are in the frames it observes and where they will move beyond them, toggling between the two tasks by changing its visual signal.
This repository is the official PyTorch implementation of our paper:

[**Generative Point Tracking and Forecasting**, *Xuanchen Lu*, *Ang Cao*, *Chao Feng*, *Andrew Owens*](https://openaccess.thecvf.com/content/CVPR2026/papers/Lu_Generative_Point_Tracking_and_Forecasting_CVPR_2026_paper.pdf),
CVPR 2026.

<div align="center">
<img src="assets/teaser.png" width="85%">
</div>

## Links
* [Project Page](https://gen-points.github.io/) (with additional video results)
* [Paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Lu_Generative_Point_Tracking_and_Forecasting_CVPR_2026_paper.pdf)

## Environment Setup
You can set up the environment from the repository root. It uses Python 3.11 and PyTorch 2.9 with CUDA 12.8.

```shell
conda env create -f environment.yml
conda activate gen-points
```

The image encoder is the pretrained DINOv3 ViT-S/16. In the repository root, clone [DINOv3](https://github.com/facebookresearch/dinov3) at the commit the code was tested with:

```shell
git clone https://github.com/facebookresearch/dinov3.git
git -C dinov3 checkout ffb4bb8
```

Then download the ViT-S/16 weights `dinov3_vits16_pretrain_lvd1689m-08c60483.pth`, which Meta provides after a download request on the DINOv3 page, into `checkpoints/`. For another location, pass `model.vision_encoder.backbone.code_dir=/path/to/dinov3 model.vision_encoder.backbone.weights_path=/path/to/weights.pth`.

Training logs to wandb and requires `wandb login`; pass `logging.wandb_mode=offline` to log locally, or `logging.wandb_mode=disabled` to turn logging off.

## Data Preparation
All datasets live under one data root, passed as `data.base_dir=/path/to/data`. The expected file structure is as follows:

```text
/path/to/data/
├── tap-vid/
│   ├── tapvid_davis/tapvid_davis.pkl     TAP-Vid DAVIS (tracking evaluation)
│   └── tapvid_kinetics/npz/*.npz         TAP-Vid Kinetics (tracking evaluation)
└── kubric/
    ├── movi_a/train/*.npz                MOVi-A (forecasting and unified training)
    ├── movi_e_panning/train/*.npz        MOVi-E Panning (tracking and unified training)
    ├── kubric_forecasting/*.npz          KubricForecasting (forecasting evaluation, in distribution)
    └── kubric_forecasting_ood/*.npz      KubricForecastingOOD (forecasting evaluation, out of distribution)
```

Evaluation reads only its evaluation datasets.

* **TAP-Vid DAVIS**: download [`tapvid_davis.zip`](https://storage.googleapis.com/dm-tapnet/tapvid_davis.zip) and extract `tapvid_davis.pkl` into `tap-vid/tapvid_davis/`.
* **TAP-Vid Kinetics**: download the labels [`tapvid_kinetics.zip`](https://storage.googleapis.com/dm-tapnet/tapvid_kinetics.zip) and the Kinetics-700-2020 validation clips, and generate the pickle shards with `generate_tapvid.py` following the [TAP-Vid instructions](https://github.com/google-deepmind/tapnet/tree/main/tapnet/tapvid#downloading-and-processing-tap-vid-kinetics). The script skips clips whose video is no longer available; our evaluation used 1,144 clips. Then convert the shards to one NPZ file per video:

  ```shell
  python datasets/convert_tapvid_kinetics_to_npz.py \
    --input-dir /path/to/tapvid_kinetics_pickles \
    --output-dir /path/to/data/tap-vid/tapvid_kinetics/npz
  ```

* **Kubric**: MOVi-A, MOVi-E Panning, and KubricForecasting and KubricForecastingOOD (the forecasting benchmark of [Boduljak et al.](https://github.com/gboduljak/what-happens-next), in and out of distribution) are converted with the scripts in [`datasets/kubric/`](datasets/kubric/README.md), which run in a separate TensorFlow environment described there.

## Training and Evaluation
### Training
```shell
# example: training the unified model on 4 GPUs
accelerate launch --num_processes 4 train.py --config-name train_unified \
  logging.name=train_unified data.base_dir=/path/to/data
```

| Config | Model |
| --- | --- |
| `train_tracking` | Tracking on MOVi-E Panning, validated on TAP-Vid DAVIS |
| `train_forecast` | Forecasting on MOVi-A, validated on KubricForecasting |
| `train_unified` | Both tasks, half of the clips from each dataset, validated on TAP-Vid DAVIS and KubricForecasting |

We train on four 48 GB NVIDIA L40S GPUs with 2 gradient accumulation steps, an effective batch of 8 clips; on a different number of GPUs, adjust `training.gradient_accumulation_steps` accordingly.

The image encoder is compiled with `torch.compile` by default (`model.vision_encoder.compile`). The number of frames it encodes changes between calls and each new count triggers a recompilation, so the first training epoch and the first evaluation are slow; set `model.vision_encoder.compile=False` to run without compilation.

### Tracking Evaluation
```shell
# example: evaluating the tracking model on TAP-Vid DAVIS and TAP-Vid Kinetics
python train.py --config-name eval_tracking \
  logging.name=eval_tracking logging.wandb_mode=disabled \
  data.base_dir=/path/to/data \
  training.load_path=checkpoints/gen_points_tracking_kubric.pth
```

Sampling is stochastic, with `evaluation_seed` 0 by default; for another seed, add `data.datasets.TAPVid_DAVIS.modes.val.evaluation_seed=1 data.datasets.TAPVid_Kinetics.modes.val.evaluation_seed=1`. The per-coordinate median over seeds forms an ensemble:

```shell
# example: the ensemble of three seeds on DAVIS
python tools/offline_tracking_metrics.py \
  seed0/TAPVid_DAVIS_predictions seed1/TAPVid_DAVIS_predictions seed2/TAPVid_DAVIS_predictions \
  --thresholds 0.9 --output davis_ensemble.json
```

### Forecasting Evaluation
```shell
# example: evaluating the forecasting model on KubricForecasting and KubricForecastingOOD
python train.py --config-name eval_forecast \
  logging.name=eval_forecast logging.wandb_mode=disabled \
  data.base_dir=/path/to/data \
  training.load_path=checkpoints/gen_points_forecasting_kubric.pth
```

## Pretrained Weights and Results
The weights are attached to the [v1.0 release](https://github.com/Charles-Lu/Generative-Point-Tracking-and-Forecasting/releases/tag/v1.0). Each file holds the exponential moving average (EMA) of the model weights after 200k optimizer updates. The results below come from the commands above at the default seed 0; the ensemble rows combine seeds 0, 1 and 2 as in Tracking Evaluation.

```shell
mkdir -p checkpoints
for model in tracking forecasting unified; do
  wget -P checkpoints https://github.com/Charles-Lu/Generative-Point-Tracking-and-Forecasting/releases/download/v1.0/gen_points_${model}_kubric.pth
done
```

Tracking on TAP-Vid, in percent (higher is better):

| Model | DAVIS AJ | DAVIS δavg | DAVIS OA | Kinetics AJ | Kinetics δavg | Kinetics OA | Weights |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Tracking | 62.9 | 76.2 | 91.2 | 50.6 | 65.9 | 86.9 | [weights](https://github.com/Charles-Lu/Generative-Point-Tracking-and-Forecasting/releases/download/v1.0/gen_points_tracking_kubric.pth) |
| Tracking (ensemble) | 64.3 | 77.5 | 91.4 | 52.5 | 66.4 | 88.2 | [weights](https://github.com/Charles-Lu/Generative-Point-Tracking-and-Forecasting/releases/download/v1.0/gen_points_tracking_kubric.pth) |
| Unified | 60.9 | 74.7 | 90.6 | 47.8 | 64.2 | 85.4 | [weights](https://github.com/Charles-Lu/Generative-Point-Tracking-and-Forecasting/releases/download/v1.0/gen_points_unified_kubric.pth) |
| Unified (ensemble) | 62.2 | 75.7 | 91.0 | 49.7 | 64.7 | 87.1 | [weights](https://github.com/Charles-Lu/Generative-Point-Tracking-and-Forecasting/releases/download/v1.0/gen_points_unified_kubric.pth) |

Forecasting on `KubricForecasting` (in distribution) and `KubricForecastingOOD` (out of distribution), lower is better:

| Model | FVMD | Best-of-K | RLTL | OOD FVMD | OOD Best-of-K | OOD RLTL | Weights |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Forecasting | 16,866 | 91.66 | 9.19 | 13,123 | 90.69 | 13.61 | [weights](https://github.com/Charles-Lu/Generative-Point-Tracking-and-Forecasting/releases/download/v1.0/gen_points_forecasting_kubric.pth) |
| Unified | 17,542 | 98.32 | 9.55 | 14,455 | 95.37 | 12.90 | [weights](https://github.com/Charles-Lu/Generative-Point-Tracking-and-Forecasting/releases/download/v1.0/gen_points_unified_kubric.pth) |

## Citation
If you find our work useful to your research, please cite:

```bibtex
@inproceedings{lu2026generative,
    author    = {Lu, Xuanchen and Cao, Ang and Feng, Chao and Owens, Andrew},
    title     = {Generative Point Tracking and Forecasting},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2026},
    pages     = {28167-28178}
}
```

## License
The code is released under the [MIT License](LICENSE). Parts of the code are adapted from [PIPs](https://github.com/aharley/pips), [Kubric](https://github.com/google-research/kubric), [SiT](https://github.com/willisma/SiT), [FVMD](https://github.com/DSL-Lab/FVMD-frechet-video-motion-distance), [pytorch-fid](https://github.com/mseitzer/pytorch-fid) and [TAPNet](https://github.com/google-deepmind/tapnet); their notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). We thank the authors of [TAP-Vid](https://github.com/google-deepmind/tapnet), [Kubric](https://github.com/google-research/kubric), [LocoTrack](https://github.com/cvlab-kaist/locotrack) for MOVi-E Panning, [Boduljak et al.](https://github.com/gboduljak/what-happens-next) for their forecasting benchmark, and [DINOv3](https://github.com/facebookresearch/dinov3).
