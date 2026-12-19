"""Shared helpers for dataset sampling, augmentation, and preprocessing.

Point coordinates are raster xy pixels with the first pixel center at 0.5
unless a function says otherwise. Random draws use the global NumPy stream of
the loader worker.
"""

from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as tvf


def check_inframe(coords_2d: np.ndarray, image_w: int, image_h: int) -> np.ndarray:
    """Return a boolean mask for points inside image bounds."""
    return (
        (coords_2d[..., 0] >= 0)
        & (coords_2d[..., 0] <= image_w)
        & (coords_2d[..., 1] >= 0)
        & (coords_2d[..., 1] <= image_h)
    )


def build_demo_grid_coords(
    grid_h: int,
    grid_w: Optional[int] = None,
    *,
    device=None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return a normalized demo grid whose coordinates lie strictly inside (0, 1)."""
    if grid_w is None:
        grid_w = grid_h

    ys = (torch.arange(grid_h, device=device, dtype=dtype) + 1) / (grid_h + 1)
    xs = (torch.arange(grid_w, device=device, dtype=dtype) + 1) / (grid_w + 1)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)


def apply_photometric_augs(
    rgbs,
    trajs: np.ndarray,
    visibles: np.ndarray,
    *,
    photo_aug,
    eraser_aug_prob: float,
    eraser_bounds,
    eraser_max: int,
    color_aug_prob: float,
    blur_aug_prob: float,
):
    """Apply the eraser, colour and blur augmentations to frames (T, H, W, 3) uint8.

    The eraser fills random boxes of slots 1 onward with their mean colour and
    marks the points inside them invisible in `visibles` (T, N), in place.
    Colour (the ranges of `photo_aug`) and blur each apply to the whole clip
    with their probability. Returns the frames as a list, trajs and visibles.
    """
    T, N, _ = trajs.shape

    rgbs = list(rgbs)
    S = len(rgbs)
    H, W = rgbs[0].shape[:2]
    assert S == T

    rgbs = [rgb.astype(np.float32) for rgb in rgbs]
    for i in range(1, S):
        if np.random.rand() < eraser_aug_prob:
            for _ in range(np.random.randint(1, eraser_max + 1)):
                xc = np.random.randint(0, W)
                yc = np.random.randint(0, H)
                dx = np.random.randint(eraser_bounds[0], eraser_bounds[1])
                dy = np.random.randint(eraser_bounds[0], eraser_bounds[1])
                x0 = np.clip(xc - dx / 2, 0, W - 1).round().astype(np.int32)
                x1 = np.clip(xc + dx / 2, 0, W - 1).round().astype(np.int32)
                y0 = np.clip(yc - dy / 2, 0, H - 1).round().astype(np.int32)
                y1 = np.clip(yc + dy / 2, 0, H - 1).round().astype(np.int32)

                # Rounded one-pixel boxes can have no area. They erase no
                # pixels or points; avoid taking the mean of an empty slice.
                if x0 == x1 or y0 == y1:
                    continue
                mean_color = np.mean(rgbs[i][y0:y1, x0:x1, :].reshape(-1, 3), axis=0)
                rgbs[i][y0:y1, x0:x1, :] = mean_color

                occ_inds = np.logical_and(
                    np.logical_and(trajs[i, :, 0] >= x0, trajs[i, :, 0] < x1),
                    np.logical_and(trajs[i, :, 1] >= y0, trajs[i, :, 1] < y1),
                )
                visibles[i, occ_inds] = 0
    rgbs = [rgb.astype(np.uint8) for rgb in rgbs]

    # The clip gates and every per-slot parameter use the loader's NumPy stream.
    # Functional torchvision transforms preserve ColorJitter's PIL operations
    # without drawing from (or reseeding) the worker's torch random stream.
    if np.random.rand() < color_aug_prob:
        operations = (tvf.adjust_brightness, tvf.adjust_contrast, tvf.adjust_saturation, tvf.adjust_hue)
        ranges = (photo_aug.brightness, photo_aug.contrast, photo_aug.saturation, photo_aug.hue)
        for slot, rgb in enumerate(rgbs):
            order = np.random.permutation(4)
            factors = [np.random.uniform(*bounds) for bounds in ranges]
            image = Image.fromarray(rgb)
            for operation in order:
                image = operations[operation](image, factors[operation])
            rgbs[slot] = np.array(image, dtype=np.uint8)
    if np.random.rand() < blur_aug_prob:
        for slot, rgb in enumerate(rgbs):
            sigma = np.random.uniform(0.05, 1.0)
            rgbs[slot] = np.array(tvf.gaussian_blur(Image.fromarray(rgb), 7, [sigma, sigma]), dtype=np.uint8)

    return rgbs, trajs, visibles


def apply_spatial_augs(
    rgbs,
    trajs: np.ndarray,
    visibles: np.ndarray,
    crop_size,
    *,
    pad_bounds,
    resize_lim,
    resize_delta: float,
    max_crop_offset: int,
    content_ratio_range,
):
    """Pad, resize, and crop raster coordinates (first pixel center at 0.5).

    Each slot is resized by three output pixels per padded-source pixel times a
    zoom that follows a random walk over the slots, with a log-uniform
    horizontal/vertical content ratio from `content_ratio_range`. A common
    enlargement makes both axes fit the crop without clamping their ratio. The
    crop window is centered on the mean slot-0 position of the visible points
    and then follows a random walk.
    """
    T, N, _ = trajs.shape

    rgbs = list(rgbs)
    S = len(rgbs)
    H, W = rgbs[0].shape[:2]
    assert S == T

    rgbs = [rgb.astype(np.float32) for rgb in rgbs]

    pad_x0 = np.random.randint(pad_bounds[0], pad_bounds[1])
    pad_x1 = np.random.randint(pad_bounds[0], pad_bounds[1])
    pad_y0 = np.random.randint(pad_bounds[0], pad_bounds[1])
    pad_y1 = np.random.randint(pad_bounds[0], pad_bounds[1])

    rgbs = [np.pad(rgb, ((pad_y0, pad_y1), (pad_x0, pad_x1), (0, 0))) for rgb in rgbs]
    trajs[:, :, 0] += pad_x0
    trajs[:, :, 1] += pad_y0
    H, W = rgbs[0].shape[:2]

    scale = np.random.uniform(resize_lim[0], resize_lim[1])
    content_ratio = np.exp(np.random.uniform(*np.log(content_ratio_range)))
    scale_x = scale
    scale_y = scale

    scale_delta_x = 0.0
    scale_delta_y = 0.0

    rgbs_scaled = []
    for s in range(S):
        if s == 1:
            scale_delta_x = np.random.uniform(-resize_delta, resize_delta)
            scale_delta_y = np.random.uniform(-resize_delta, resize_delta)
        elif s > 1:
            scale_delta_x = scale_delta_x * 0.8 + np.random.uniform(-resize_delta, resize_delta) * 0.2
            scale_delta_y = scale_delta_y * 0.8 + np.random.uniform(-resize_delta, resize_delta) * 0.2
        scale_x = scale_x + scale_delta_x
        scale_y = scale_y + scale_delta_y

        scale_xy = (scale_x + scale_y) * 0.5
        scale_x = scale_x * 0.5 + scale_xy * 0.5
        scale_y = scale_y * 0.5 + scale_xy * 0.5

        scale_x = np.clip(scale_x, 0.2, 2.0)
        scale_y = np.clip(scale_y, 0.2, 2.0)

        pixels_y = 3.0 * scale_y
        pixels_x = 3.0 * content_ratio * scale_x
        enlargement = max(1.0, (crop_size[0] + 10) / (H * pixels_y),
                          (crop_size[1] + 10) / (W * pixels_x))
        H_new = int(np.ceil(H * pixels_y * enlargement))
        W_new = int(np.ceil(W * pixels_x * enlargement))
        # The walk stays in zoom units, excluding the minimum-fit enlargement.
        # Use actual integer raster dimensions for image/point alignment.

        rgbs_scaled.append(cv2.resize(rgbs[s], (W_new, H_new), interpolation=cv2.INTER_LINEAR))
        trajs[s, :, 0] *= W_new / float(W)
        trajs[s, :, 1] *= H_new / float(H)
    rgbs = rgbs_scaled

    ok_inds = visibles[0, :] > 0
    vis_trajs = trajs[:, ok_inds]

    if vis_trajs.shape[1] > 0:
        mid_x = np.mean(vis_trajs[0, :, 0])
        mid_y = np.mean(vis_trajs[0, :, 1])
    else:
        mid_y = crop_size[0]
        mid_x = crop_size[1]

    x0 = int(mid_x - crop_size[1] // 2)
    y0 = int(mid_y - crop_size[0] // 2)

    offset_x = 0
    offset_y = 0

    for s in range(S):
        if s == 1:
            offset_x = np.random.randint(-max_crop_offset, max_crop_offset)
            offset_y = np.random.randint(-max_crop_offset, max_crop_offset)
        elif s > 1:
            offset_x = int(offset_x * 0.8 + np.random.randint(-max_crop_offset, max_crop_offset + 1) * 0.2)
            offset_y = int(offset_y * 0.8 + np.random.randint(-max_crop_offset, max_crop_offset + 1) * 0.2)
        x0 = x0 + offset_x
        y0 = y0 + offset_y

        H_new, W_new = rgbs[s].shape[:2]
        if H_new == crop_size[0]:
            y0 = 0
        else:
            y0 = min(max(0, y0), H_new - crop_size[0] - 1)

        if W_new == crop_size[1]:
            x0 = 0
        else:
            x0 = min(max(0, x0), W_new - crop_size[1] - 1)

        rgbs[s] = rgbs[s][y0:y0 + crop_size[0], x0:x0 + crop_size[1]]
        trajs[s, :, 0] -= x0
        trajs[s, :, 1] -= y0

    return np.stack(rgbs).astype(np.uint8), trajs


def apply_flip_augs(
    rgbs,
    trajs: np.ndarray,
    *,
    h_flip_prob: float,
    v_flip_prob: float,
):
    """Flip images and raster coordinates (first pixel center at 0.5)."""
    rgbs = list(rgbs)
    H_new, W_new = rgbs[0].shape[:2]

    h_flipped = False
    v_flipped = False

    if np.random.rand() < h_flip_prob:
        h_flipped = True
        rgbs = [rgb[:, ::-1] for rgb in rgbs]
    if np.random.rand() < v_flip_prob:
        v_flipped = True
        rgbs = [rgb[::-1] for rgb in rgbs]

    if h_flipped:
        trajs[:, :, 0] = W_new - trajs[:, :, 0]
    if v_flipped:
        trajs[:, :, 1] = H_new - trajs[:, :, 1]

    return np.stack(rgbs).astype(np.uint8), trajs


def sample_tracks_by_query_t(
    *,
    coords_2d: np.ndarray,
    visibility: np.ndarray,
    validity: Optional[np.ndarray] = None,
    query_t: np.ndarray,
    output_seq_len: int,
    image_w: int,
    image_h: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[dict]]:
    """Sample per-query tracks from visible and in-frame points.

    Returns:
      final_coords_2d, final_visibility, final_validity, error
      - On success, `error` is None.
      - On failure, `final_*` are None and `error` contains metadata.
    """
    if validity is None:
        validity = np.ones_like(visibility, dtype=bool)

    num_coords = int(query_t.shape[0])
    final_coords_2d = np.zeros((num_coords, output_seq_len, 2), dtype=np.float32)
    final_visibility = np.zeros((num_coords, output_seq_len), dtype=bool)
    final_validity = np.zeros((num_coords, output_seq_len), dtype=bool)

    for t in range(output_seq_len):
        points_at_t = query_t == t
        num_points_at_t = int(points_at_t.sum())

        visible_mask = validity[:, t] & visibility[:, t] & check_inframe(coords_2d[:, t], image_w, image_h)
        masked_coords_2d = coords_2d[visible_mask]
        masked_visibility = visibility[visible_mask]
        masked_validity = validity[visible_mask]

        if len(masked_coords_2d) < num_points_at_t:
            return None, None, None, {
                "reason": "insufficient_visible_points",
                "t": t,
                "required": num_points_at_t,
                "available": int(len(masked_coords_2d)),
            }

        sampling_mask = np.zeros(len(masked_coords_2d), dtype=bool)
        sampling_mask[:num_points_at_t] = True
        np.random.shuffle(sampling_mask)

        masked_coords_2d = masked_coords_2d[sampling_mask]
        masked_visibility = masked_visibility[sampling_mask]
        masked_validity = masked_validity[sampling_mask]

        if np.any(np.isnan(masked_coords_2d)):
            return None, None, None, {"reason": "nan_coords", "t": t}

        final_coords_2d[points_at_t] = masked_coords_2d
        final_visibility[points_at_t] = masked_visibility
        final_validity[points_at_t] = masked_validity

    return final_coords_2d, final_visibility, final_validity, None


def resize_coords_2d_inplace(
    coords_2d: np.ndarray,
    *,
    input_w: int,
    input_h: int,
    output_w: int,
    output_h: int,
) -> None:
    """Rescale raster xy coordinates; the first pixel center is at 0.5."""
    coords_2d[..., 0] = coords_2d[..., 0] / input_w * output_w
    coords_2d[..., 1] = coords_2d[..., 1] / input_h * output_h


def normalize_coords_2d_inplace(
    coords_2d,
    *,
    image_w: int,
    image_h: int,
) -> None:
    """Normalize raster xy coordinates by image width and height."""
    coords_2d[..., 0] = coords_2d[..., 0] / image_w
    coords_2d[..., 1] = coords_2d[..., 1] / image_h
