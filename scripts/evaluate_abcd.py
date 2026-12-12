"""Compare the four exported underwaterMachine PLYs with identical cameras and black backgrounds.

Run from a gaussian-splatting checkout with its root on PYTHONPATH. This script
reads the exported PLYs only; the training-time background is intentionally absent.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import cv2 as cv
import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation


# Fixed on the real photographs in the 2026-12-10 comparison. Boxes are xyxy,
# upper bounds exclusive. Each dark feature uses a core and an annular collar.
REGIONS = {
    "0025": {
        "title": "Front panel and sockets",
        "edge": [760, 212, 841, 378],
        "detail": [503, 144, 699, 247],
        "circles": [(551, 190, 16, 34, 43), (651, 194, 16, 34, 43)],
        "pivot": [505, 155, 696, 322],
        "water": [938, 208, 1085, 339],
    },
    "0097": {
        "title": "Side frame and connector",
        "edge": [864, 199, 956, 413],
        "detail": [515, 329, 623, 419],
        "circles": [(554, 352, 3.5, 7, 10), (588, 352, 3.5, 7, 10), (582, 382, 3.5, 7, 10)],
        "pivot": [513, 330, 621, 420],
        "water": [1007, 214, 1141, 344],
    },
    "0161": {
        "title": "Low-contrast rear panel",
        "edge": [769, 226, 848, 372],
        "detail": [180, 223, 309, 283],
        "circles": [(204, 254, 4, 9, 12), (239, 254, 4, 9, 12), (286, 254, 3, 7, 10)],
        # Too few sparse features in the marked patch for a reliable orbit pivot.
    },
    "0209": {
        "title": "Side cylinder and rail",
        "edge": [187, 209, 264, 354],
        "detail": [603, 378, 709, 467],
        "circles": [(653, 420, 10, 24, 30)],
        "pivot": [510, 190, 693, 441],
        "water": [49, 173, 134, 334],
    },
}
METHODS = ("A", "B", "C", "D")
ANGLES = (-7, 7)
SIZE = (1171, 579)


def crop(image, box):
    x0, y0, x1, y1 = box
    return image[y0:y1, x0:x1]


def read_views(source):
    reconstruction = pycolmap.Reconstruction(str(source / "sparse/0"))
    images = {image.name: image for image in reconstruction.images.values()}
    heldout = sorted(images)[::8]
    if len(images) != 278 or len(heldout) != 35:
        raise ValueError("Expected the 278-image underwaterMachine COLMAP model")
    views = {}
    for key, regions in REGIONS.items():
        name = key + ".png"
        if name not in heldout:
            raise ValueError(f"{name} does not belong to the LLFF holdout")
        image = images[name]
        camera = image.camera
        if camera.model_name != "PINHOLE" or (camera.width, camera.height) != SIZE:
            raise ValueError(f"Unexpected camera for {name}: {camera}")
        fx, fy, cx, cy = camera.params
        if not np.allclose([cx, cy], np.array(SIZE) / 2, atol=0.01):
            raise ValueError("The renderer expects centered intrinsics")
        path = source / "images" / name
        photo = cv.imread(str(path), cv.IMREAD_COLOR)
        if photo is None or photo.shape[:2] != SIZE[::-1]:
            raise ValueError(f"Expected native-resolution photo at {path}")
        pose = image.cam_from_world
        if callable(pose):
            pose = pose()
        rotation = pose.rotation.matrix()
        center = image.projection_center()
        view = dict(photo=photo, photo_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    rotation=rotation, center=center, fx=fx, fy=fy)
        if "pivot" in regions:
            x0, y0, x1, y1 = regions["pivot"]
            points = [reconstruction.point3D(p.point3D_id).xyz for p in image.points2D
                      if p.has_point3D() and x0 <= p.xy[0] < x1 and y0 <= p.xy[1] < y1]
            pivot = np.median(points, axis=0) if points else None
            if len(points) < 30 or (pivot - center) @ rotation[2] <= 0.1:
                raise ValueError(f"Insufficient support for the orbit pivot in {name}")
            view.update(pivot=pivot, pivot_count=len(points),
                        pivot_depth=float((pivot - center) @ rotation[2]))
        views[key] = view
    return views


def camera_at(view, angle=0):
    import torch
    from scene.cameras import MiniCam
    from utils.graphics_utils import getProjectionMatrix

    rotation, center = view["rotation"], view["center"]
    if angle:
        pivot = view["pivot"]
        spin = Rotation.from_rotvec(math.radians(angle) * rotation[1])
        rotation = rotation @ spin.as_matrix().T
        center = pivot + spin.apply(center - pivot)

    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = -rotation @ center
    matrix = torch.from_numpy(matrix).T.cuda()
    width, height = SIZE
    fov_x = 2 * math.atan(width / (2 * view["fx"]))
    fov_y = 2 * math.atan(height / (2 * view["fy"]))
    projection = getProjectionMatrix(0.01, 100.0, fov_x, fov_y).T.cuda()
    return MiniCam(width, height, fov_y, fov_x, 0.01, 100.0, matrix, matrix @ projection)


def render_rgb(camera, model, pipeline):
    import torch
    from gaussian_renderer import render
    from render import SPARSE_ADAM_AVAILABLE

    rgb = render(camera, model, pipeline, torch.zeros(3, device="cuda"),
                 separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
    if not torch.isfinite(rgb).all():
        raise ValueError("Non-finite RGB rendering")
    return cv.cvtColor((rgb.permute(1, 2, 0) * 255).round().byte().cpu().numpy(), cv.COLOR_RGB2BGR)


def opacity_maps(camera, model, pipeline, view):
    import torch
    from gaussian_renderer import render

    # Black splats on white yield the residual transmittance, independent of SH color.
    white = torch.ones(3, device="cuda")
    black = torch.zeros_like(model.get_xyz)

    def opacity():
        transmission = render(camera, model, pipeline, white, override_color=black)["render"]
        return 1.0 - transmission.mean(dim=0).cpu().numpy()

    xyz = model.get_xyz
    depth = (xyz - xyz.new_tensor(view["center"])) @ xyz.new_tensor(view["rotation"][2])
    near = (depth > 0.01) & (depth < 0.90 * view["pivot_depth"])
    all_layers = opacity()
    original = model._opacity
    try:
        model._opacity = original.masked_fill(~near[:, None], -100.0)
        front = opacity()
    finally:
        model._opacity = original
    return {"all": all_layers, "front": front}


def gradient(gray):
    dx = cv.Sobel(gray, cv.CV_32F, 1, 0, scale=1 / 8)
    dy = cv.Sobel(gray, cv.CV_32F, 0, 1, scale=1 / 8)
    return cv.magnitude(dx, dy)


def detail_stats(image, photo, regions):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype(np.float32)
    reference = cv.cvtColor(photo, cv.COLOR_BGR2GRAY).astype(np.float32)
    stats = {}
    for region in ("edge", "detail"):
        patch = crop(gray, regions[region])
        target = crop(reference, regions[region])
        slopes = gradient(patch)
        stats[region] = {
            "gray_mae": float(np.abs(patch - target).mean()),
            "gray_rmse": float(np.sqrt(np.mean((patch - target) ** 2))),
            "gradient_p95": float(np.percentile(slopes, 95)),
            "gradient_mae": float(np.abs(slopes - gradient(target)).mean()),
        }
    contrasts = []
    for x, y, radius, inner, outer in regions["circles"]:
        rows, cols = np.ogrid[-outer:outer + 1, -outer:outer + 1]
        distance = np.hypot(rows, cols)
        patch = gray[y - outer:y + outer + 1, x - outer:x + outer + 1]
        core = np.median(patch[distance <= radius])
        rim = np.median(patch[(distance >= inner) & (distance <= outer)])
        contrasts.append(float(rim - core))
    stats["dark_feature_contrasts"] = contrasts
    return stats


def board(rows, labels, title, width, height):
    pad, top, row_gap = 12, 77, 37
    canvas = np.full((top + len(rows) * (height + row_gap) + pad,
                      pad + len(labels) * (width + pad), 3), (30, 25, 22), np.uint8)

    def caption(label, x, y, scale=0.58):
        cv.putText(canvas, label, (x, y), cv.FONT_HERSHEY_SIMPLEX, scale,
                   (234, 239, 243), 1, cv.LINE_AA)

    caption(title, pad, 26, 0.68)
    for index, label in enumerate(labels):
        caption(label, pad + index * (width + pad), 59, 0.66)
    for row, (name, images) in enumerate(rows):
        if len(images) != len(labels):
            raise ValueError(f"Incomplete comparison for {name}")
        y = top + row * (height + row_gap)
        caption(name, pad, y + 16)
        for col, image in enumerate(images):
            x = pad + col * (width + pad)
            h, w = image.shape[:2]
            scale = min(width / w, height / h)
            w, h = round(w * scale), round(h * scale)
            interpolation = cv.INTER_NEAREST if scale >= 1 else cv.INTER_AREA
            resized = cv.resize(image, (w, h), interpolation=interpolation)
            left = x + (width - w) // 2
            upper = y + 24 + (height - h) // 2
            canvas[upper:upper + h, left:left + w] = resized
    return canvas


def save_board(path, *args):
    image = board(*args)
    for quality in (95, 90, 85, 78):
        ok, data = cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, quality])
        if ok and 0 < data.nbytes < 4_900_000:
            path.write_bytes(data.tobytes())
            return
    raise RuntimeError(f"Failed to encode {path} under 4.9 MB")


def evaluate(source, root, out, iteration, pipeline):
    import torch
    from gaussian_renderer import GaussianModel

    out.mkdir(parents=True, exist_ok=True)
    paths = {key: root / key / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"
             for key in METHODS}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    views = read_views(source)
    cameras = {key: camera_at(view) for key, view in views.items()}
    side_cameras = {(key, angle): camera_at(view, angle) for key, view in views.items()
                    if "pivot" in view for angle in ANGLES}
    side = {index: [] for index in side_cameras}
    layers = {(key, layer): [] for key, view in views.items()
              if "pivot" in view for layer in ("all", "front")}
    rendered = {key: [view["photo"]] for key, view in views.items()}
    report = {
        "iteration": iteration, "size": SIZE, "gaussian_counts": {}, "frames": {},
        "protocol": [
            "Raw exported PLY on black at fixed native-resolution test and orbit views.",
            "Test images are every eighth sorted COLMAP name beginning at index zero.",
            "Grayscale scale 0–255. Smaller MAE and gradient MAE indicate closer agreement.",
            "Compare gradient p95 and collar-minus-core contrast to the photograph, not their maxima.",
            "Silhouette crops include background. Use interior detail crops for appearance comparisons.",
            "Opacity is measured at the original camera. Front uses centers at least 10% closer than the local device pivot.",
            "All opacity values describe projected model coverage, not physical transparency or geometry ground truth.",
            "Synthetic side views have no matching photographs.",
        ],
    }
    for key, view in views.items():
        frame = {
            "regions": REGIONS[key], "photo_sha256": view["photo_sha256"],
            "results": {"GT": detail_stats(view["photo"], view["photo"], REGIONS[key])},
        }
        if "pivot" in view:
            frame.update(pivot_depth=view["pivot_depth"], pivot_count=view["pivot_count"],
                         orbit_angles_deg=ANGLES, pivot_xyz=view["pivot"].tolist())
        report["frames"][key] = frame
    for method, path in paths.items():
        model = GaussianModel(3)
        model.load_ply(str(path))
        report["gaussian_counts"][method] = len(model.get_xyz)
        for key, view in views.items():
            image = render_rgb(cameras[key], model, pipeline)
            rendered[key].append(image)
            stats = detail_stats(image, view["photo"], REGIONS[key])
            report["frames"][key]["results"][method] = stats
            if "pivot" not in view:
                continue
            for angle in ANGLES:
                index = key, angle
                side[index].append(render_rgb(side_cameras[index], model, pipeline))
            maps = opacity_maps(cameras[key], model, pipeline, view)
            water = REGIONS[key]["water"]
            for layer, values in maps.items():
                patch = crop(values, water)
                stats[f"water_{layer}_median"] = float(np.median(patch))
                stats[f"water_{layer}_p90"] = float(np.percentile(patch, 90))
                panel = cv.cvtColor((values * 255).round().astype(np.uint8), cv.COLOR_GRAY2BGR)
                cv.rectangle(panel, tuple(water[:2]), tuple(water[2:]), (58, 211, 255), 3)
                layers[key, layer].append(panel)
        print(f"{method}  {len(model.get_xyz)} Gaussians  {path}", flush=True)
        del model
        torch.cuda.empty_cache()

    labels = ("Held-out photo",) + METHODS
    full = [(f"{key}   {REGIONS[key]['title']}", images) for key, images in rendered.items()]
    details = []
    for key, images in rendered.items():
        for region in ("edge", "detail"):
            name = f"{key}   {REGIONS[key]['title']}   /   {region}"
            details.append((name, [crop(image, REGIONS[key][region]) for image in images]))
    orbit = [(f"{key}   {angle:+d} deg", images) for (key, angle), images in side.items()]
    opacity = [(f"{key}   {layer}", images) for (key, layer), images in layers.items()]
    save_board(out / f"heldout_views_{iteration}.jpg", full, labels,
               "Fixed test views   /   exported PLY on black", 430, 214)
    save_board(out / f"device_details_{iteration}.jpg", details, labels,
               "Identical crops   /   exported PLY on black", 342, 215)
    save_board(out / f"novel_side_{iteration}.jpg", orbit, METHODS,
               "Shared orbit around device   /   exported PLY on black", 486, 241)
    save_board(out / f"water_opacity_{iteration}.jpg", opacity, METHODS,
               "Opacity   /   white is opaque   /   measured water patches outlined in yellow", 486, 241)
    (out / f"metrics_abcd_{iteration}.json").write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def main():
    from arguments import PipelineParams

    parser = argparse.ArgumentParser(description=__doc__)
    params = PipelineParams(parser)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iteration", type=int, default=30000)
    args = parser.parse_args()
    import torch

    with torch.no_grad():
        evaluate(args.source, args.root, args.out, args.iteration, params.extract(args))


if __name__ == "__main__":
    main()
