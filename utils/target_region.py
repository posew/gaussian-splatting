"""Bound object Gaussians, model smooth water separately and test empty rays."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from utils.colmap_seeds import build_track_support


class TargetRegion:
    """Union of oriented boxes in the COLMAP world frame, sharing one basis."""

    def __init__(self, path, device="cuda"):
        spec = json.loads(Path(path).read_text())
        boxes = spec.get("boxes", [spec])
        axes = np.array(spec["axes"], dtype=np.float64)
        centers = np.array([box["center"] for box in boxes]) @ axes.T
        radii = np.array([box["half_extent"] for box in boxes])
        if (not np.allclose(axes @ axes.T, np.eye(3), atol=1e-5)
                or not all(np.allclose(box["axes"], axes) for box in boxes)
                or not np.isfinite(centers).all() or not np.isfinite(radii).all()
                or not (radii > 0).all()):
            raise ValueError("Expected finite boxes with positive sizes and shared orthonormal axes")
        self.axes = torch.as_tensor(axes, dtype=torch.float32, device=device)
        self.lower = torch.as_tensor(centers - radii, dtype=torch.float32, device=device)
        self.upper = torch.as_tensor(centers + radii, dtype=torch.float32, device=device)

    def crop(self, points):
        xyz = torch.as_tensor(points.points, dtype=torch.float32, device=self.axes.device)
        local = xyz @ self.axes.T
        inside = ((local[:, None] >= self.lower) & (local[:, None] <= self.upper)).all(-1)
        keep = inside.any(1).cpu().numpy()
        if keep.sum() < 4:
            raise ValueError("Fewer than four initial points in target region")
        print(f"[target] kept {keep.sum()} of {len(keep)} COLMAP seeds")
        return points._replace(points=points.points[keep], colors=points.colors[keep],
                               normals=points.normals[keep])

    @torch.no_grad()
    def constrain(self, xyz):
        # Project out-of-domain centers to the nearest box, including new children.
        # Leave interior points bit-identical, avoiding repeated round-trip drift.
        local = xyz @ self.axes.T
        delta = local[:, None].clamp(self.lower, self.upper) - local[:, None]
        nearest = delta.square().sum(-1).argmin(1)
        move = delta[torch.arange(len(xyz), device=xyz.device), nearest]
        xyz.add_(move @ self.axes)


def water_plate(rgb):
    """Estimate low spatial frequencies of cyan water, in this training view only."""
    # Typical green-painted metal is redder or less blue than the water in this tank.
    red, green, blue = rgb
    weights = np.clip((blue - green + 0.13) / 0.10, 0, 1)
    weights *= np.clip((0.23 - red) / 0.10, 0, 1) * np.clip((green - 0.25) / 0.12, 0, 1)
    pooled = cv2.resize(np.dstack([rgb.transpose(1, 2, 0) * weights[..., None], weights]),
                        (40, 20), interpolation=cv2.INTER_AREA)
    estimate = pooled[..., :3].sum((0, 1)) / max(1e-6, pooled[..., 3].sum())
    if weights.mean() < 0.01:
        estimate = np.median(rgb, axis=(1, 2))
    # Broad interpolation only fills holes where foreground hides the background.
    for sigma in (5.0, 1.2):
        avg = cv2.GaussianBlur(pooled, (0, 0), sigma)
        estimate = (avg[..., :3] + 0.025 * estimate) / (avg[..., 3:] + 0.025)
    return torch.from_numpy(estimate.transpose(2, 0, 1).copy()).float()


def ray_bands(camera, samples, device):
    """Keep a safety margin in front of each independently triangulated surface."""
    height, width = camera.image_height, camera.image_width
    # A foreground observation wins over a more distant observation at an edge.
    z = np.full((height, width), np.inf, np.float32)
    for u, v, depth in sorted(samples, key=lambda sample: -sample[2]):
        cv2.circle(z, (int(u * width), int(v * height)), 3, float(depth), -1)
    flat = z.ravel()
    pixels = np.flatnonzero(np.isfinite(flat))
    ordered = pixels[np.argsort(flat[pixels])]
    # Split supported rays by depth. Two bands fit in the auxiliary RGB pass.
    bands = []
    for group in np.array_split(ordered, min(8, len(ordered))):
        cutoff = float(np.percentile(flat[group], 5)) * 0.94
        valid = group[flat[group] >= cutoff / 0.95]
        if len(valid):
            bands.append((cutoff, torch.as_tensor(valid, device=device)))
    return bands


class TargetRendering:
    def __init__(self, scene, source, visibility, water_weight=0.035, protection=""):
        if not np.isfinite(water_weight) or water_weight < 0:
            raise ValueError("target_water_weight must be finite and nonnegative")
        self.water_weight = water_weight
        self.protection = {}
        if protection:
            folder = Path(protection)
            cameras = scene.getTrainCameras()
            if {f.name for f in folder.glob("*.png")} != {c.image_name for c in cameras}:
                raise ValueError("Protection maps must exactly match the training split")
            for cam in cameras:
                arr = cv2.imread(str(folder / cam.image_name), cv2.IMREAD_UNCHANGED)
                if (arr is None or arr.dtype != np.uint8 or
                        arr.shape != (cam.image_height, cam.image_width)):
                    raise ValueError(f"Invalid protection map for {cam.image_name}")
                # Area fraction of protected pixels in the downsampled training view.
                self.protection[cam.image_name] = torch.from_numpy(arr).to(cam.world_view_transform.device)
            print(f"[target] protection={folder} views={len(self.protection)} factor=0.25")
        print(f"[target] water_weight={water_weight} background=plate visibility={visibility}")
        self.plates = {}
        self.bands = {}
        self.next_pair = {}
        self.visibility = visibility
        self.samples_seen = 0
        self.visibility_sum = 0.0
        if visibility:
            samples = {}
            names = {cam.image_name for cam in scene.getTrainCameras()}
            support = build_track_support(source, names, depth_samples=samples)
            for camera in scene.getTrainCameras():
                rays = samples.get(camera.image_name)
                if rays:
                    self.bands[camera.image_name] = ray_bands(camera, rays, "cuda")
            if not self.bands:
                raise ValueError("Visibility requires reliable training-view tracks")
            print("[target] support", support.stats, "views with rays", len(self.bands),
                  "observations", sum(map(len, samples.values())))

    def composite(self, camera, gaussians, pipe, render, image, gt, iteration):
        name = camera.image_name
        if name not in self.plates:
            self.plates[name] = water_plate(gt.detach().cpu().numpy()).to(image.device)
        plate = F.interpolate(self.plates[name][None], size=gt.shape[1:],
                              mode="bilinear", align_corners=False)[0]
        xyz = gaussians.get_xyz.detach()
        colors = torch.zeros_like(xyz)
        colors[:, 0] = 1
        bands = self.bands.get(name)
        selected = []
        if bands and iteration > 1500:
            view = camera.world_view_transform
            depth = xyz @ view[:3, 2] + view[3, 2]
            start = self.next_pair.get(name, 0)
            selected = [bands[(start + j) % len(bands)] for j in range(min(2, len(bands)))]
            self.next_pair[name] = (start + 2) % len(bands)
            for channel, (limit, _) in enumerate(selected, 1):
                colors[:, channel] = (depth < limit).float()

        # Same rasterizer, occlusion order and footprint as the RGB render.
        # R gives sum(T_i alpha_i), G/B give the portions before two depth planes.
        auxiliary = render(camera, gaussians, pipe, image.new_zeros(3), override_color=colors)
        aux = auxiliary["render"]
        alpha = aux[0]
        composed = image + (1 - alpha) * plate
        agreement = torch.exp(-((gt - plate).square().mean(dim=0)) / (2 * 0.055 ** 2))
        # Change the water-colour prior alone. Keep plate composition and visibility loss.
        if self.protection:
            agreement = agreement * (1.0 - self.protection[name].float() * (0.75 / 255.0))
        penalty = self.water_weight * (agreement * alpha).mean()
        if selected:
            near = [aux[k].flatten().index_select(0, indices).mean()
                    for k, (_, indices) in enumerate(selected, 1)]
            visibility_cost = torch.stack(near).mean()
            penalty = penalty + 0.025 * min(1., (iteration - 1500) / 2000.) * visibility_cost
            self.samples_seen += 1
            self.visibility_sum = self.visibility_sum + visibility_cost.detach()
        if iteration % 5000 == 0:
            print(f"[target] iter={iteration} plates={len(self.plates)} "
                  f"visibility_steps={self.samples_seen} "
                  f"mean_front_alpha={self.visibility_sum / max(self.samples_seen, 1):.6f}")
        return composed, penalty, auxiliary["viewspace_points"]
