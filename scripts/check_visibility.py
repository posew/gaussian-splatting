"""Evaluate the exported layer at fixed holes/rails and triangulated test observations."""
from pathlib import Path
import argparse
import json
import numpy as np
import cv2 as cv
import pycolmap
from evaluate_abcd import camera_at, render_rgb, save_board, METHODS, SIZE, crop


def prepare(src, boxfile):
    rec = pycolmap.Reconstruction(str(src / 'sparse/0'))
    images = sorted(rec.images.values(), key=lambda x: x.name)
    held = images[::8]
    assert len(held) == 35
    train_ids = {im.image_id for n, im in enumerate(images) if n % 8}
    boxes = json.loads(boxfile.read_text())['boxes']
    Rb = np.array(boxes[0]['axes'])
    bounds = np.array([b['center'] for b in boxes]) @ Rb.T
    radii = np.array([b['half_extent'] for b in boxes])
    accepted = {}
    for point_id, pt in rec.points3D.items():
        if pt.error > 1.5:
            continue
        if np.sum([obs.image_id in train_ids for obs in pt.track.elements]) < 3:
            continue
        if np.any(np.all(np.abs(pt.xyz @ Rb.T - bounds) <= radii, axis=-1)):
            accepted[point_id] = pt.xyz
    data = {}
    for im in held:
        pose = im.cam_from_world
        if callable(pose):
            pose = pose()
        R, center = pose.rotation.matrix(), im.projection_center()
        fx, fy, cx, cy = im.camera.params
        assert np.allclose([cx, cy], np.array(SIZE) / 2, atol=.01)
        coords = {}
        for p in im.points2D:
            if not p.has_point3D() or p.point3D_id not in accepted:
                continue
            x, y, z = R @ (accepted[p.point3D_id] - center)
            if z <= 0 or np.linalg.norm(np.array([fx*x/z+cx, fy*y/z+cy])-p.xy) > 1.5:
                continue
            u, v = np.floor(p.xy).astype(int)
            if 2 <= u < SIZE[0]-2 and 2 <= v < SIZE[1]-2:
                coords[v, u] = min(z, coords.get((v, u), np.inf))
        ordered = np.array(sorted([(z, v, u) for (v, u), z in coords.items()]))
        if len(ordered) < 12:
            raise RuntimeError((im.name, len(ordered)))
        photo = cv.imread(str(src / 'images' / im.name))
        data[im.name] = (dict(center=center, rotation=R, fx=fx, fy=fy), ordered, photo)
    return data


def stats(v):
    v = np.asarray(v, dtype=float)
    return {'mean': float(v.mean()), 'median': float(np.median(v)),
            'p90': float(np.percentile(v, 90))}


def evaluate(args, pipeline):
    import torch
    from gaussian_renderer import GaussianModel, render
    data = prepare(args.source, args.box)
    patches = json.loads(args.patches.read_text())
    grouped = {}
    for p in patches:
        assert p['image'] in data
        grouped.setdefault(p['image'], {})[p['kind']] = p['xyxy']
    out = {'notes': [
        'All groups use the same raw layer on black, degree 3 SH. Equal weight per image.',
        'Gaps/solids are four pairs chosen solely from photographs before viewing results.',
        'Band thresholds are at most 90% of COLMAP depth for these test rays, in 24 bins per image.',
        'Targets are box-limited tracks seen in 3+ train views and a test view, <=1.5px point and test errors.',
        'The COLMAP solution is shared, not independent geometry truth. Textured features are over-represented.',
        'Alpha uses compositing contributions, not raw Gaussian counts. Occlusion and real edges can contribute.'
    ], 'count': sum(len(d[1]) for d in data.values()), 'groups': {}}
    boards = {}
    for name, regions in grouped.items():
        x1,y1,x2,y2 = np.array(list(regions.values())).reshape(-1,4).T
        box = [x1.min()-45, y1.min()-35, x2.max()+45, y2.max()+35]
        photo = data[name][2]
        annotated = photo.copy()
        for region, color in zip(('gap','solid'), ((30,212,250),(135,246,94))):
            x,y,r,b = regions[region]
            cv.rectangle(annotated, (x-1,y-1), (r,b), color, 1)
        boards[name] = box, [crop(annotated, box)], [crop(annotated, box)]
    for method in METHODS:
        model = GaussianModel(3)
        path = args.root / method / 'point_cloud/iteration_30000/point_cloud.ply'
        model.load_ply(str(path))
        xyz = model.get_xyz
        bg = xyz.new_zeros(3)
        frames, patch_stats = {}, {}
        for name, (view, pts, photo) in data.items():
            cam = camera_at(view)
            rgb = render_rgb(cam, model, pipeline)
            alpha = render(cam, model, pipeline, bg, override_color=torch.ones_like(xyz))['render'][0].cpu().numpy()
            if name in grouped:
                box, photos, opacities = boards[name]
                photos.append(crop(rgb, box))
                opacities.append(cv.cvtColor((crop(alpha, box)*255).round().astype(np.uint8), cv.COLOR_GRAY2BGR))
                result = {}
                for kind, win in grouped[name].items():
                    result[kind] = stats(crop(alpha, win))
                    if kind == 'solid':
                        result[kind]['rgb_mae'] = float(cv.absdiff(crop(rgb, win), crop(photo, win)).mean())
                patch_stats[name] = result
            z = (xyz - xyz.new_tensor(view['center'])) @ xyz.new_tensor(view['rotation'][2])
            front = []
            chunks = np.array_split(pts, min(len(pts), 24))
            # Each pass evaluates three independent depth limits with the same ordered transmittance.
            for start in range(0, len(chunks), 3):
                chunk = chunks[start:start+3]
                limits = xyz.new_tensor([c[0, 0]*.9 for c in chunk] + [0.]*(3-len(chunk)))
                colors = (z[:,None] < limits).float()
                image = render(cam, model, pipeline, bg, override_color=colors)['render']
                for k, group in enumerate(chunk):
                    v,u = group[:,1:].astype(int).T
                    front.append(image[k,v,u])
            f = torch.cat(front).cpu().numpy()
            v,u = pts[:,1:].astype(int).T
            err = cv.blur(cv.absdiff(photo, rgb).astype(np.float32), (5,5))[v,u]
            frames[name] = dict(n=len(pts), front=float(f.mean()), front_over_0_1=float((f>.1).mean()),
                                alpha=float(alpha[v,u].mean()), rgb_mae_5x5=float(err.mean()))
        summary = {k:float(np.mean([s[k] for s in frames.values()])) for k in ('front','front_over_0_1','alpha','rgb_mae_5x5')}
        for kind in ('gap','solid'):
            summary[kind+'_alpha'] = float(np.mean([s[kind]['mean'] for s in patch_stats.values()]))
        summary['solid_rgb_mae'] = float(np.mean([s['solid']['rgb_mae'] for s in patch_stats.values()]))
        out['groups'][method] = dict(summary=summary, frames=frames, patches=patch_stats)
        print(method, out['count'], summary, flush=True)
        del model, xyz
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, (_, photos, opacities) in boards.items():
        rows.append((key+'   /   color', photos))
        rows.append((key+'   /   opacity', opacities))
    save_board(args.out / 'rail_gaps_30000.jpg', rows, ('Photo',)+METHODS,
               'Yellow = gap    Green = metal    /    white = opaque, black = empty', 328, 210)
    (args.out / 'visibility_30000.json').write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    from arguments import PipelineParams
    import torch
    parser = argparse.ArgumentParser()
    p = PipelineParams(parser)
    for flag in ('source','root','box','patches','out'):
        parser.add_argument('--'+flag, required=True, type=Path)
    args = parser.parse_args()
    with torch.no_grad():
        evaluate(args, p.extract(args))
