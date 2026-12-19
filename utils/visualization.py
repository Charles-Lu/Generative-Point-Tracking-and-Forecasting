import matplotlib
import numpy as np

import mediapy as media

import cv2
import os


def unnormalize(image):
    return image * np.array([[0.229, 0.224, 0.225]]) + np.array([[0.485, 0.456, 0.406]])


def video_to_uint8(video):
    if video.dtype == np.uint8 and video.shape[-1] == 3:
        return video
    video = unnormalize(video.transpose(0, 2, 3, 1)) * 255
    return np.clip(np.rint(video), 0, 255).astype(np.uint8)


def generate_2d_collate(
        videos_list,
        points_2d_gt_list,
        points_2d_pred_list,
        points_2d_pred_repeats_list=None,  # [B * (repeats, N, T, 2)]
        points_seg_id_list=None,
        points_visibility_gt_list=None,
        points_validity_gt_list=None,
        points_visibility_pred_list=None,
        points_visibility_pred_repeats_list=None,  # [B * (repeats, N, T, 1)]
        points_query_t_list=None,
        pred_plot_background=True,
        save_path="/tmp",
        file_name="tmp.mp4"):
    """
    Collate visualization grid:
      columns = [video | gt-over-video | pred | (repeats x pred) | median-error-over-video]
      The prediction and repeat columns are drawn over the video with pred_plot_background
      and on black without it.
      The median-error column stays blank without segmentation ids.
      Occluded points are drawn as hollow circles.
    """
    B = len(videos_list)
    _, _, H, W = videos_list[0].shape
    T = max([video.shape[0] for video in videos_list])
    gap = 30  # gap size between tiles

    color_map = matplotlib.colormaps.get_cmap('jet')

    if points_2d_pred_repeats_list is not None:
        repeats_counts = [
            (points_2d_pred_repeats_list[b].shape[0] if points_2d_pred_repeats_list[b] is not None else 0)
            for b in range(B)
        ]
    else:
        repeats_counts = [0] * B
    repeats_max = max(repeats_counts) if repeats_counts else 0

    prediction_column = 2
    error_column = prediction_column + 1 + repeats_max
    num_cols = error_column + 1

    canvas_height = H * B + gap * (B - 1)
    canvas_width = W * num_cols + gap * (num_cols - 1)
    canvas = np.ones((T, canvas_height, canvas_width, 3), dtype=np.uint8) * 255

    for b in range(B):
        y_start = b * (H + gap)
        y_end = y_start + H

        def col_span(ci):
            x_start = ci * (W + gap)
            x_end = x_start + W
            return x_start, x_end

        video = videos_list[b]
        t = video.shape[0]

        video_vis = video
        video_vis_u8 = video_to_uint8(video_vis)

        points_2d_gt = points_2d_gt_list[b]
        points_2d_pred = points_2d_pred_list[b]
        points_visibility_gt = points_visibility_gt_list[b] if points_visibility_gt_list is not None else None
        points_validity_gt = points_validity_gt_list[b] if points_validity_gt_list is not None else None
        points_visibility_pred = points_visibility_pred_list[b] if points_visibility_pred_list is not None else None
        points_query_t = points_query_t_list[b] if points_query_t_list is not None else None

        num_points, num_frames = points_2d_gt.shape[:2]
        num_pred_points = points_2d_pred.shape[0]
        sorted_indices = None
        mask_bg = None

        if num_points != num_pred_points:
            cmap_norm = matplotlib.colors.Normalize(vmin=0, vmax=num_pred_points - 1)
            points_color_gt = np.array(color_map(cmap_norm(np.arange(num_points))))[:, :3] * 255
            points_color_pred = np.array(color_map(cmap_norm(np.arange(num_pred_points))))[:, :3] * 255
            points_color_gt = points_color_gt.reshape(num_points, 1, 3).repeat(num_frames, axis=1)
            points_color_pred = points_color_pred.reshape(num_pred_points, 1, 3).repeat(num_frames, axis=1)

        elif points_seg_id_list is not None:
            color_map_seg = matplotlib.colormaps.get_cmap('tab20')
            points_seg_id = points_seg_id_list[b]
            idx = points_seg_id
            cmap_norm = lambda x: x - 1
            base_rgb = (np.asarray(color_map_seg(cmap_norm(idx)))[:, :3] * 255).clip(max=255)
            mask_bg = (points_seg_id == 0)
            if np.any(mask_bg):
                base_rgb[mask_bg] = 127
            rgb_frames = np.repeat(base_rgb[:, None, :], num_frames, axis=1)
            points_color_gt = points_color_pred = rgb_frames
        else:
            points_2d_query = points_2d_gt[np.arange(num_points), points_query_t]
            sorted_indices = np.argsort(points_2d_query[:, 1])
            points_2d_gt = points_2d_gt[sorted_indices]
            points_2d_pred = points_2d_pred[sorted_indices]
            points_visibility_gt = points_visibility_gt[sorted_indices] if points_visibility_gt is not None else None
            points_validity_gt = points_validity_gt[sorted_indices] if points_validity_gt is not None else None
            points_visibility_pred = points_visibility_pred[sorted_indices] if points_visibility_pred is not None else None

            cmap_norm = matplotlib.colors.Normalize(vmin=0, vmax=num_points - 1)
            points_color_gt = np.array(color_map(cmap_norm(np.arange(num_points))))[:, :3] * 255
            points_color_pred = np.array(color_map(cmap_norm(np.arange(num_points))))[:, :3] * 255
            points_color_gt = points_color_gt.reshape(num_points, 1, 3).repeat(num_frames, axis=1)
            points_color_pred = points_color_pred.reshape(num_points, 1, 3).repeat(num_frames, axis=1)

        x_start, x_end = col_span(0)
        canvas[:t, y_start:y_end, x_start:x_end] = video_vis_u8

        x_start, x_end = col_span(1)
        canvas[:t, y_start:y_end, x_start:x_end] = plot_2d_tracks(
            video_vis_u8,
            points_2d_gt,
            points_color_gt,
            points_visibility_gt,
            points_validity=points_validity_gt,
            video_is_uint8=True,
        )

        x_start, x_end = col_span(prediction_column)
        if not pred_plot_background:
            canvas[:t, y_start:y_end, x_start:x_end] = plot_2d_tracks_on_black(
                points_2d_pred,
                points_color_pred,
                points_visibility_pred,
                mask_bg=mask_bg,
                H=H, W=W, T=t,
            )
        else:
            canvas[:t, y_start:y_end, x_start:x_end] = plot_2d_tracks(
                video_vis_u8,
                points_2d_pred,
                points_color_pred,
                points_visibility_pred,
                video_is_uint8=True,
            )

        repeats_b = repeats_counts[b]
        if repeats_b > 0 and points_2d_pred_repeats_list is not None:
            pred_repeats = points_2d_pred_repeats_list[b]
            vis_repeats = points_visibility_pred_repeats_list[b]

            if sorted_indices is not None:
                pred_repeats = pred_repeats[:, sorted_indices]
                vis_repeats = vis_repeats[:, sorted_indices]

            for r in range(repeats_b):
                x_start, x_end = col_span(prediction_column + 1 + r)

                if not pred_plot_background:
                    canvas[:t, y_start:y_end, x_start:x_end] = plot_2d_tracks_on_black(
                        pred_repeats[r],
                        points_color_pred,
                        vis_repeats[r],
                        mask_bg=mask_bg,
                        H=H, W=W, T=t,
                    )
                else:
                    canvas[:t, y_start:y_end, x_start:x_end] = plot_2d_tracks(
                        video_vis_u8,
                        pred_repeats[r],
                        points_color_pred,
                        vis_repeats[r],
                        video_is_uint8=True,
                    )

        if points_seg_id_list is not None:
            x_start, x_end = col_span(error_column)
            canvas[:t, y_start:y_end, x_start:x_end] = plot_median_error_overlay(
                video_vis_u8,
                points_2d_gt,
                points_2d_pred,
                points_seg_id_list[b],
                video_is_uint8=True,
            )

    file_path = os.path.join(save_path, file_name)
    media.write_video(file_path, canvas, fps=12)
    return file_path



def plot_2d_tracks(video, points_2d, points_color, points_visibility,
                   points_validity=None, tracks_leave_trace=16, alpha_decay=True,
                   video_is_uint8=False):
    """Visualize 2D point trajectories over video.

    Visible points are filled circles and occluded points hollow circles; the
    trails also run through occluded positions.
    """
    num_points, num_frames = points_2d.shape[:2]

    if video_is_uint8:
        video_u8 = video.astype(np.uint8, copy=False)
    else:
        video_u8 = video_to_uint8(video)

    _, H, W, _ = video_u8.shape
    points_2d_int = np.rint(points_2d).astype(np.int32)
    xs = points_2d_int[:, :, 0]
    ys = points_2d_int[:, :, 1]

    if points_validity is None:
        points_validity = np.ones((num_points, num_frames), dtype=bool)
    else:
        points_validity = points_validity[..., 0].astype(bool) if points_validity.ndim == 3 else points_validity.astype(bool)

    infront_cameras = (xs > 0) & (xs < W) & (ys > 0) & (ys < H) & points_validity

    if points_visibility is None:
        visibles = np.ones((num_points, num_frames), dtype=bool)
    else:
        visibles = points_visibility[..., 0].astype(bool) if points_visibility.ndim == 3 else points_visibility.astype(bool)

    points_color_u8 = np.clip(np.rint(points_color), 0, 255).astype(np.uint8)
    if points_color_u8.ndim == 2:
        points_color_u8 = np.repeat(points_color_u8[:, None, :], num_frames, axis=1)

    frames = np.empty((num_frames, H, W, 3), dtype=np.uint8)

    for t in range(num_frames):
        frame = video_u8[t].copy()
        hist_start = max(0, t - tracks_leave_trace)
        hist_len = t - hist_start + 1

        if hist_len > 1:
            line_x = xs[:, hist_start:t + 1]
            line_y = ys[:, hist_start:t + 1]
            line_infront = infront_cameras[:, hist_start:t + 1]

            for s in range(hist_len - 1):
                img = frame.copy()
                seg_t = hist_start + s + 1
                valid = line_infront[:, s] & line_infront[:, s + 1]

                valid_idx = np.flatnonzero(valid)
                for i in valid_idx:
                    cv2.line(
                        frame,
                        (line_x[i, s], line_y[i, s]),
                        (line_x[i, s + 1], line_y[i, s + 1]),
                        points_color_u8[i, seg_t].tolist(),
                        1,
                        cv2.LINE_AA,
                    )

                alpha = 1.0 if not alpha_decay else (s + 1) / max(1, (hist_len - 1))
                frame = cv2.addWeighted(frame, alpha, img, 1 - alpha, 0)

        draw_vis = infront_cameras[:, t] & visibles[:, t]
        for i in np.flatnonzero(draw_vis):
            cv2.circle(frame, (xs[i, t], ys[i, t]), 3, points_color_u8[i, t].tolist(), -1, cv2.LINE_AA)

        draw_occ = infront_cameras[:, t] & (~visibles[:, t])
        for i in np.flatnonzero(draw_occ):
            cv2.circle(frame, (xs[i, t], ys[i, t]), 3, points_color_u8[i, t].tolist(), 1, cv2.LINE_AA)

        frames[t] = frame

    return frames


def plot_2d_tracks_on_black(points_2d, points_color, points_visibility,
                            H, W, T, mask_bg=None, points_validity=None, tracks_leave_trace=16):
    """Draw trajectories on a solid black background instead of the video;
    background points (mask_bg) get smaller circles."""
    num_points, num_frames = points_2d.shape[:2]
    assert T == num_frames, "T must match the time dimension of points_2d."

    points_2d_int = np.rint(points_2d).astype(np.int32)
    xs = points_2d_int[:, :, 0]
    ys = points_2d_int[:, :, 1]

    if points_validity is None:
        points_validity = np.ones((num_points, num_frames), dtype=bool)
    else:
        points_validity = points_validity[..., 0].astype(bool) if points_validity.ndim == 3 else points_validity.astype(bool)

    infront_cameras = (xs > 0) & (xs < W) & (ys > 0) & (ys < H) & points_validity

    if points_visibility is None:
        visibles = np.ones((num_points, num_frames), dtype=bool)
    else:
        visibles = points_visibility[..., 0].astype(bool) if points_visibility.ndim == 3 else points_visibility.astype(bool)

    points_color_u8 = np.clip(np.rint(points_color), 0, 255).astype(np.uint8)
    if points_color_u8.ndim == 2:
        points_color_u8 = np.repeat(points_color_u8[:, None, :], num_frames, axis=1)

    if mask_bg is None:
        mask_bg = np.zeros((num_points,), dtype=bool)
    else:
        mask_bg = mask_bg.astype(bool)

    point_radius = np.where(mask_bg, 2, 3)
    frames = np.empty((num_frames, H, W, 3), dtype=np.uint8)

    for t in range(num_frames):
        frame = np.zeros((H, W, 3), dtype=np.uint8)

        if tracks_leave_trace > 0:
            hist_start = max(0, t - tracks_leave_trace)
            hist_len = t - hist_start + 1
            if hist_len > 1:
                line_x = xs[:, hist_start:t + 1]
                line_y = ys[:, hist_start:t + 1]
                line_infront = infront_cameras[:, hist_start:t + 1]

                for s in range(hist_len - 1):
                    img = frame.copy()
                    valid = line_infront[:, s] & line_infront[:, s + 1]

                    valid_idx = np.flatnonzero(valid)
                    for i in valid_idx:
                        cv2.line(
                            frame,
                            (line_x[i, s], line_y[i, s]),
                            (line_x[i, s + 1], line_y[i, s + 1]),
                            points_color_u8[i, t].tolist(),
                            1,
                            cv2.LINE_AA,
                        )
                    alpha = (s + 1) / max(1, (hist_len - 1))
                    frame = cv2.addWeighted(frame, alpha, img, 1 - alpha, 0)

        draw_vis = infront_cameras[:, t] & visibles[:, t]
        for i in np.flatnonzero(draw_vis):
            cv2.circle(frame, (xs[i, t], ys[i, t]), int(point_radius[i]), points_color_u8[i, t].tolist(), -1, cv2.LINE_AA)

        draw_occ = infront_cameras[:, t] & (~visibles[:, t])
        for i in np.flatnonzero(draw_occ):
            cv2.circle(frame, (xs[i, t], ys[i, t]), int(point_radius[i]), points_color_u8[i, t].tolist(), 1, cv2.LINE_AA)

        frames[t] = frame

    return frames


def plot_median_error_overlay(video, points_2d_gt, points_2d_pred, points_seg_id, video_is_uint8=False):
    """
    For each seg_id != 0 and for each frame t:
      - compute median (x,y) across points that belong to seg_id at frame t
      - draw GT median (filled), Pred median (hollow), and a line connecting them
      - overlay on the video (so motion is visible over time)
    """
    if video_is_uint8:
        video_u8 = video.astype(np.uint8, copy=False)
    else:
        video_u8 = video_to_uint8(video)

    T, H, W, _ = video_u8.shape

    ids = np.unique(points_seg_id)
    ids = ids[ids != 0]  # ignore background

    if len(ids) == 0:
        return video_u8  # nothing to draw

    # consistent per-id colors
    cmap = matplotlib.colormaps.get_cmap('gist_rainbow')
    norm = matplotlib.colors.Normalize(vmin=0, vmax=max(1, len(ids) - 1))
    id_to_bgr = {sid: tuple((np.asarray(cmap(norm(i))[:3]) * 255).astype(np.uint8).tolist()) for i, sid in enumerate(ids)}

    sid_to_mask = {sid: (points_seg_id == sid) for sid in ids}
    sid_to_gt_median = {sid: np.rint(np.median(points_2d_gt[sid_to_mask[sid]], axis=0)).astype(np.int32) for sid in ids}
    sid_to_pr_median = {sid: np.rint(np.median(points_2d_pred[sid_to_mask[sid]], axis=0)).astype(np.int32) for sid in ids}

    frames = np.empty((T, H, W, 3), dtype=np.uint8)
    for t in range(T):
        frame = video_u8[t].copy()
        for sid in ids:
            gx, gy = sid_to_gt_median[sid][t]
            px, py = sid_to_pr_median[sid][t]
            color = id_to_bgr[sid]

            # draw GT (filled) and Pred (hollow) medians if in-bounds
            if 0 <= gx < W and 0 <= gy < H:
                cv2.circle(frame, (gx, gy), 5, color, -1, cv2.LINE_AA)
            if 0 <= px < W and 0 <= py < H:
                cv2.circle(frame, (px, py), 5, color, 2, cv2.LINE_AA)

            # connect if both valid
            if (0 <= gx < W and 0 <= gy < H) and (0 <= px < W and 0 <= py < H):
                cv2.line(frame, (gx, gy), (px, py), color, 2, cv2.LINE_AA)

        frames[t] = frame
    return frames
