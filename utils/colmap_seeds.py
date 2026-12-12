"""
colmap_seeds.py - 从 COLMAP sparse 生成每帧的 "种子 mask"

对应 IntentSplat_Plan.md M1.3

关键洞察: COLMAP 的 `images.bin` 里, 每个 Image 已经带 `xys` (每个 2D 观测的
像素坐标) 和 `point3D_ids` (对应的 3D 点 id, <=0 表示未三角化).

  -> **不需要重新投影**! 直接用 xys[point3D_ids > 0] 就是该视角的所有稳定
     3D 观测点在图像上的像素坐标, 是天然的 "多视角一致的物体表面点".

  -> 每个种子点画半径 R 的圆, union 起来 = seed mask, 与 wm_kmeans_ab
     做 elementwise maximum 融合, 可以补足弱纹理表面的漏检 (铁皮平面上有
     稳定 feature match 但 kmeans 分不出颜色).

这个思路与 `weight_map_utils.compute_sfm_kde_weight_map` 是同源的; 区别:
  - sfm_kde: 用高斯 KDE 得到连续密度图
  - colmap_seeds: 用离散圆盘并集得到 {0,1} 二值 seed, 用来 "无条件抬升"
                  某些像素的 wm
"""

import os
import struct
from collections import defaultdict

import numpy as np
import cv2


def _read_sparse(source_path: str):
    """
    读 source_path/sparse/0/images.bin + cameras.bin.
    返回 (extrs_dict, intrs_dict).
    """
    from scene.colmap_loader import (
        read_extrinsics_binary, read_intrinsics_binary,
    )
    sparse_dir = os.path.join(source_path, "sparse", "0")
    images_bin = os.path.join(sparse_dir, "images.bin")
    cameras_bin = os.path.join(sparse_dir, "cameras.bin")
    if not (os.path.exists(images_bin) and os.path.exists(cameras_bin)):
        raise FileNotFoundError(
            f"COLMAP seeds 需要 {images_bin} 和 {cameras_bin}, 请先跑 COLMAP.")
    return read_extrinsics_binary(images_bin), read_intrinsics_binary(cameras_bin)


def build_seed_mask_for_image(H: int, W: int, xys: np.ndarray,
                              point3D_ids: np.ndarray,
                              radius_px: int = 15) -> np.ndarray:
    """
    单帧种子 mask.

    Args:
        H, W:         目标分辨率
        xys:          (M, 2) 该视角的 2D 观测像素 (COLMAP 原始分辨率下)
        point3D_ids:  (M,) 对应 3D 点 id; <=0 视为未三角化, 忽略
        radius_px:    每个种子的画圆半径

    注意: 这里的 xys 是 COLMAP 原始分辨率下的坐标, **需要外部先缩到 (H, W)**.
    """
    mask = np.zeros((H, W), dtype=np.uint8)
    valid = point3D_ids > 0
    if valid.sum() == 0:
        return mask
    pts = xys[valid]
    for x, y in pts:
        xi = int(round(x))
        yi = int(round(y))
        if 0 <= xi < W and 0 <= yi < H:
            cv2.circle(mask, (xi, yi), radius_px, 1, thickness=-1)
    return mask


def build_colmap_seed_masks(source_path: str, target_hw: tuple = None,
                             radius_px: int = 15) -> dict:
    """
    对 source_path/sparse/0 里所有帧构建种子 mask.

    Args:
        source_path:   COLMAP scene 根
        target_hw:     (H, W) 训练分辨率; None 时用 intrinsic 原分辨率
        radius_px:     每个种子画圆半径 (target_hw 下的像素数)

    Returns:
        {image_name_stem: uint8 (H, W)}  (stem 例如 "0001", 不含扩展名)
    """
    extrs, intrs = _read_sparse(source_path)
    out = {}
    for img_id, extr in extrs.items():
        stem = os.path.splitext(extr.name)[0]
        cam = intrs[extr.camera_id]
        H_full, W_full = int(cam.height), int(cam.width)

        if target_hw is not None:
            H_use, W_use = int(target_hw[0]), int(target_hw[1])
            sx = W_use / float(W_full)
            sy = H_use / float(H_full)
        else:
            H_use, W_use = H_full, W_full
            sx = sy = 1.0

        xys = extr.xys.copy().astype(np.float32)
        xys[:, 0] *= sx
        xys[:, 1] *= sy
        # radius 按最短边比例微调 (下采样时 seed 圆同比缩)
        r_use = max(3, int(round(radius_px * min(sx, sy))))
        mask = build_seed_mask_for_image(H_use, W_use, xys, extr.point3D_ids,
                                          radius_px=r_use)
        out[stem] = mask
    return out


class TrackSupport:
    """Rasterize scored training observations on demand, at the render resolution."""

    def __init__(self, names, observations, stats):
        self._names = names
        self._observations = observations
        self.stats = stats

    def mask(self, image_name, height, width, radius_px=15):
        """Return a float32 mask in [0, 1]; radius_px is at native COLMAP resolution."""
        mask = np.zeros((height, width), dtype=np.float32)
        observations = self._observations.get(self._names.get(str(image_name)))
        if observations is None:
            return mask

        native_width, native_height, xys, scores = observations
        scale = np.array([width / native_width, height / native_height])
        radius = max(3, round(radius_px * min(scale))) if radius_px > 0 else 0
        # COLMAP's first pixel has center (0.5, 0.5).
        centers = np.floor(xys * scale).astype(np.int32)
        for (x, y), score in zip(centers, scores):
            cv2.circle(mask, (int(x), int(y)), radius, float(score), thickness=-1)
        return mask


def _read_track_cameras(path):
    from scene.colmap_loader import Camera

    # The training reader's text path asserts PINHOLE. Here both pinhole models are supported.
    cameras = {}
    with open(path, encoding="utf-8") as file:
        for line in file:
            fields = line.split()
            if not fields or fields[0].startswith("#"):
                continue
            camera_id, model, width, height, *params = fields
            camera_id = int(camera_id)
            cameras[camera_id] = Camera(camera_id, model, int(width), int(height),
                                        np.array(params, dtype=np.float64))
    return cameras


def _track_image_names(extrinsics):
    aliases = defaultdict(set)
    exact_names = {}
    for image_id, image in extrinsics.items():
        exact_names[image.name] = image_id
        basename = os.path.basename(image.name)
        for name in (basename, os.path.splitext(image.name)[0], os.path.splitext(basename)[0]):
            aliases[name].add(image_id)
    names = {name: next(iter(ids)) for name, ids in aliases.items() if len(ids) == 1}
    names.update(exact_names)
    return names


def _score_track(xys, rays, rotations, translations, focals, principal_points):
    # Least-squares intersection of world rays, with a refit after rejecting bad reprojections.
    ray_normal = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    centers = -np.einsum("nji,nj->ni", rotations, translations)
    ray_rhs = np.einsum("nij,nj->ni", ray_normal, centers)
    inliers = np.ones(len(xys), dtype=bool)
    for _ in range(2):
        try:
            point = np.linalg.solve(ray_normal[inliers].sum(axis=0), ray_rhs[inliers].sum(axis=0))
        except np.linalg.LinAlgError:
            return None
        projected = rotations @ point + translations
        depth = projected[:, 2]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            projected_xys = projected[:, :2] / depth[:, None] * focals + principal_points
            error = np.linalg.norm(projected_xys - xys, axis=1)
        accepted = (depth > 0) & (error <= 4.0)
        if accepted.sum() < 2:
            return None
        if np.array_equal(inliers, accepted):
            break
        inliers = accepted

    inlier_rays = rays[inliers]
    min_cosine = np.abs(inlier_rays @ inlier_rays.T).min()
    parallax_deg = np.degrees(np.arccos(np.clip(min_cosine, 0.0, 1.0)))
    reprojection_px = np.median(error[inliers])
    n_views = len(inlier_rays)
    # Keep tracks without a third-view check below the 0.3 densification threshold.
    view_score = 0.25 if n_views == 2 else 1.0 - 0.7 * np.exp(-(n_views - 2) / 1.5)
    angle_score = -np.expm1(-(parallax_deg / 3.0) ** 2)
    error_score = 1.0 / (1.0 + (reprojection_px / 1.5) ** 2)
    score = view_score * angle_score * error_score * np.sqrt(inliers.mean())
    return inliers, float(score), depth


def build_track_support(source_path, train_names, depth_samples=None):
    """Score named training observations, using COLMAP point IDs only to group tracks."""
    from scene.colmap_loader import read_extrinsics_text, qvec2rotmat

    sparse_dir = os.path.join(source_path, "sparse", "0")
    try:
        try:
            extrinsics, cameras = _read_sparse(source_path)
        except FileNotFoundError:
            extrinsics = read_extrinsics_text(os.path.join(sparse_dir, "images.txt"))
            cameras = _read_track_cameras(os.path.join(sparse_dir, "cameras.txt"))
    except (OSError, ValueError, IndexError, KeyError, struct.error) as error:
        return TrackSupport({}, {}, {"status": "unavailable", "reason": str(error)})

    names = _track_image_names(extrinsics)
    requested = {str(name) for name in train_names}
    train_ids = sorted({names[name] for name in requested if name in names})
    dimensions, rotations, translations, focals, principal_points = [], [], [], [], []
    tracks = defaultdict(list)
    for image_id in train_ids:
        image = extrinsics[image_id]
        camera = cameras.get(image.camera_id)
        if camera is None or camera.width <= 0 or camera.height <= 0:
            continue
        if camera.model == "SIMPLE_PINHOLE" and len(camera.params) == 3:
            f, cx, cy = camera.params
            focal = (f, f)
        elif camera.model == "PINHOLE" and len(camera.params) == 4:
            fx, fy, cx, cy = camera.params
            focal = (fx, fy)
        else:
            continue
        quaternion_norm = np.linalg.norm(image.qvec)
        if (min(focal) <= 0 or quaternion_norm <= 0
                or not np.isfinite([*camera.params, quaternion_norm, *image.tvec]).all()):
            continue

        rotation = qvec2rotmat(image.qvec / quaternion_norm)
        principal_point = (cx, cy)
        view_index = len(dimensions)
        dimensions.append((image_id, camera.width, camera.height))
        rotations.append(rotation)
        translations.append(image.tvec)
        focals.append(focal)
        principal_points.append(principal_point)

        xys = image.xys
        valid = ((image.point3D_ids >= 0) & (xys >= 0).all(axis=1)
                 & (xys < [camera.width, camera.height]).all(axis=1))
        ids, unique_indexes = np.unique(image.point3D_ids[valid], return_index=True)
        xys = xys[valid][unique_indexes]
        normalized = (xys - principal_point) / focal
        rays = np.column_stack((normalized, np.ones(len(xys)))) @ rotation
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        for point_id, xy, ray in zip(ids, xys, rays):
            tracks[point_id].append((view_index, xy, ray))

    rotations, translations = np.asarray(rotations), np.asarray(translations)
    focals, principal_points = np.asarray(focals), np.asarray(principal_points)
    support_by_view = defaultdict(list)
    scores = []
    two_view_tracks = 0
    for track in tracks.values():
        if len(track) < 2:
            continue
        view_indices, xys, rays = map(np.asarray, zip(*track))
        result = _score_track(xys, rays, rotations[view_indices], translations[view_indices],
                              focals[view_indices], principal_points[view_indices])
        if result is None:
            continue
        inliers, score, depth = result
        if depth_samples is not None and score >= 0.5 and inliers.sum() >= 3:
            for index in np.flatnonzero(inliers):
                image_id, width, height = dimensions[view_indices[index]]
                name = extrinsics[image_id].name
                u, v = xys[index] / (width, height)
                depth_samples.setdefault(name, []).append((u, v, depth[index]))
        scores.append(score)
        two_view_tracks += int(inliers.sum() == 2)
        for view_index, xy in zip(view_indices[inliers], xys[inliers]):
            support_by_view[view_index].append((*xy, score))

    observations = {}
    for view_index, (image_id, width, height) in enumerate(dimensions):
        if view_index not in support_by_view:
            continue
        scored_xys = np.asarray(support_by_view[view_index], dtype=np.float32)
        # Draw strong disks last so overlaps always keep the maximum support.
        scored_xys = scored_xys[np.argsort(scored_xys[:, 2])]
        observations[image_id] = (width, height, scored_xys[:, :2], scored_xys[:, 2])
    return TrackSupport(names, observations, {
        "status": "ready" if observations else "empty",
        "requested_views": len(requested),
        "matched_views": len(train_ids),
        "supported_views": len(dimensions),
        "views_with_scored_tracks": len(observations),
        "tracks_seen": len(tracks),
        "tracks_scored": len(scores),
        "tracks_above_0_3": int(np.count_nonzero(np.asarray(scores) > 0.3)),
        "two_view_tracks_scored": two_view_tracks,
    })


# ─────────────────────────────────────────────
# 独立可执行: 预计算并保存到 source_path/colmap_seeds/
# ─────────────────────────────────────────────

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--source_path", required=True, help="COLMAP scene 根 (含 sparse/0)")
    ap.add_argument("--out_dir", default=None,
                    help="种子 mask 输出目录, 默认 <source_path>/colmap_seeds")
    ap.add_argument("--target_h", type=int, default=None)
    ap.add_argument("--target_w", type=int, default=None)
    ap.add_argument("--radius", type=int, default=15)
    args = ap.parse_args()

    hw = None
    if args.target_h and args.target_w:
        hw = (args.target_h, args.target_w)
    masks = build_colmap_seed_masks(args.source_path, target_hw=hw,
                                    radius_px=args.radius)
    out_dir = args.out_dir or os.path.join(args.source_path, "colmap_seeds")
    os.makedirs(out_dir, exist_ok=True)
    n_pos = 0
    for stem, m in masks.items():
        cv2.imwrite(os.path.join(out_dir, stem + ".png"), m * 255)
        n_pos += int(m.sum() > 0)
    print(f"[colmap_seeds] wrote {len(masks)} masks to {out_dir} ({n_pos} non-empty)")


if __name__ == "__main__":
    main()
