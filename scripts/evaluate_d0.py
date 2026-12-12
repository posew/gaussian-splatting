"""Fixed D/D0 comparison. Run in the experimental GS checkout using PYTHONPATH=.:scripts."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2 as cv
import numpy as np

METHODS = ('D', 'D0')
THRESHOLDS = (.35, .5, .65)
LABEL_SHA = 'bc363f69cd26c22bc685ae25c72c2ee0c7425857d4aab208b0733259bedc3d3b'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def measure(alpha, rgb, gt, r):
    """Opacity-only silhouette plus independent interior RGB error, per annotated photograph."""
    y0, y1 = r['y0'], r['y1']
    frac = (np.arange(y1-y0)+.5)/(y1-y0)
    left = r['left0'] + frac*(r['left1']-r['left0'])
    right = r['right0'] + frac*(r['right1']-r['right0'])
    mid = (left+right)/2
    assert np.all((right-left)>10)
    xs = np.arange(alpha.shape[1])[None,:]+.5
    core = (xs>=left[:,None]+3) & (xs<right[:,None]-3)
    a = alpha[y0:y1]
    err = cv.absdiff(rgb[y0:y1],gt[y0:y1])[core]
    gaps = []
    for k in ['gap_left','gap_right']:
        if r[k]:
            x,y,u,v = r[k]
            gaps.append(float(alpha[y:v,x:u].mean()))
    results=dict(core_alpha=float(a[core].mean()), gap_alpha=float(np.mean(gaps)),
                 gap_by_side=gaps, core_rgb_mae=float(err.mean()), true_width=float(np.mean(right-left)))
    results['separation'] = results['core_alpha'] - results['gap_alpha']
    # Only score boundaries adjoining open water. Restrict comparisons to a
    # local stripe to avoid counting other parts beyond the labelled rail.
    lo = left-10 if r['gap_left'] else mid
    hi = right+10 if r['gap_right'] else mid
    stripe = (xs>=lo[:,None]) & (xs<hi[:,None])
    actual = (xs>=left[:,None]) & (xs<right[:,None]) & stripe
    results['thresholds'] = {}
    for threshold in THRESHOLDS:
        mask = a>=threshold
        pred = mask & stripe
        hits = 0
        widths = []
        breaks = 0
        for i,c in enumerate(np.floor(mid).astype(int)):
            # Missing center means neither edge can receive credit.
            if not mask[i,c]:
                breaks+=1
                if r['gap_left'] and r['gap_right']:
                    widths.append(0)
                continue
            l = c
            h = c+1
            while l>0 and mask[i,l-1]:
                l-=1
            while h<a.shape[1] and mask[i,h]:
                h+=1
            if r['gap_left']:
                hits += int(abs(l-left[i])<=3)
            if r['gap_right']:
                hits += int(abs(h-right[i])<=3)
            if r['gap_left'] and r['gap_right']:
                widths.append(h-l)
        values = dict(iou=float((actual&pred).sum()/(actual|pred).sum()),
                      edge_hit_3px=hits/(len(mid)*len(gaps)), missing_center=breaks/len(mid))
        if widths:
            values['width_mae_px'] = float(np.mean(np.abs(np.asarray(widths)-(right-left))))
            values['median_width_px'] = float(np.median(widths))
        results['thresholds'][str(threshold)] = values
    return results

def summarize(frames, selected, method):
    fs = [val[method] for val in frames.values() if val['group'] in selected]
    if not fs:
        return {}
    result={k:float(np.mean([f[k] for f in fs])) for k in
            ('gap_alpha','core_alpha','separation','core_rgb_mae')}
    result['n']=len(fs)
    result['thresholds']={}
    for t in THRESHOLDS:
        ts = [f['thresholds'][str(t)] for f in fs]
        result['thresholds'][str(t)]={
            k:float(np.mean([d[k] for d in ts if k in d]))
            for k in ('iou','edge_hit_3px','missing_center','width_mae_px')
            if any(k in d for d in ts)}
    return result

def check_labels(rails, data):
    assert len({r['image'] for r in rails})==len(rails)==7
    assert all(r['image'] in data for r in rails)
    for group, n in [('strong',3),('weak',3),('diagnostic',1)]:
        assert sum(r['group']==group for r in rails)==n

def run(args):
    import torch
    import evaluate_abcd as ev
    import check_visibility as vis
    from gaussian_renderer import GaussianModel, render
    from arguments import PipelineParams
    assert digest(args.rails)==LABEL_SHA
    rails=json.loads(args.rails.read_text())
    args.box=args.root/'box.json'
    args.patches=args.root/'gap_patches.json'
    out=args.out
    views=out/'views'
    views.mkdir(parents=True, exist_ok=True)
    parser=argparse.ArgumentParser()
    pipe=PipelineParams(parser).extract(parser.parse_args([]))
    ev.METHODS=vis.METHODS=METHODS
    ev.evaluate(args.source,args.root,out,30000,pipe)
    vis.evaluate(args,pipe)
    data=vis.prepare(args.source, args.box)
    check_labels(rails,data)
    gallery=ev.read_views(args.source)
    cases=set(gallery) | {'0057','0089','0185','0217'} | {r['image'][:4] for r in rails}
    by_name = {r['image']:r for r in rails}
    controls = {'roi_sha256':LABEL_SHA,'frames':{},'summary':{},'models':{}}
    tiles={}
    for r in rails:
        name=r['image']
        x=int((r['left0']+r['right0']+r['left1']+r['right1'])/4)
        w=180
        x0=max(0,min(x-w//2,ev.SIZE[0]-w))
        box=[x0,r['y0']-14,x0+w,r['y1']+14]
        photo=data[name][2].copy()
        cv.line(photo,(r['left0'],r['y0']),(r['left1'],r['y1']),(36,220,249),1)
        cv.line(photo,(r['right0'],r['y0']),(r['right1'],r['y1']),(36,220,249),1)
        tiles[name]=(box,[ev.crop(photo,box)])
        controls['frames'][name]={'group':r['group'],'note':r['note']}
    def save(path,im):
        assert cv.imwrite(str(path),im,[cv.IMWRITE_JPEG_QUALITY,96] if path.suffix=='.jpg' else [cv.IMWRITE_PNG_COMPRESSION,4])
        if path.stat().st_size>=4_900_000:
            raise RuntimeError(path)
    for method in METHODS:
        path=args.root/method/'point_cloud/iteration_30000/point_cloud.ply'
        model=GaussianModel(3)
        model.load_ply(str(path))
        controls['models'][method]=dict(count=len(model.get_xyz),sha256=digest(path))
        for key in sorted(cases):
            name=key+'.png'
            view,_,gt=data[name]
            if method==METHODS[0]:
                save(views/(key+'_GT.jpg'),gt)
            if 'pivot' in gallery.get(key,{}):
                view=gallery[key]
                angles=[0,-7,7]
            else:
                angles=[0]
            for angle in angles:
                cam=ev.camera_at(view,angle)
                rgb=ev.render_rgb(cam,model,pipe)
                alpha=render(cam,model,pipe,model.get_xyz.new_zeros(3),
                             override_color=torch.ones_like(model.get_xyz))['render'][0].cpu().numpy()
                if not np.isfinite(alpha).all() or not np.isfinite(rgb).all():
                    raise ValueError(name)
                tag=key+{0:'',7:'_p7',-7:'_m7'}[angle]+'_'+method
                save(views/(tag+'.jpg'),rgb)
                gray=(alpha*255).round().astype(np.uint8)
                save(views/(tag+'_alpha.png'),gray)
                if not angle and name in by_name:
                    controls['frames'][name][method]=measure(alpha,rgb,gt,by_name[name])
                    box,items=tiles[name]
                    items.extend([ev.crop(rgb,box),cv.cvtColor(ev.crop(gray,box),cv.COLOR_GRAY2BGR)])
        del model
        torch.cuda.empty_cache()
    for tag,subset in [('six',['weak','strong']),('weak',['weak']),('strong',['strong']),('diagnostic',['diagnostic'])]:
        controls['summary'][tag]={m:summarize(controls['frames'],subset,m) for m in METHODS}
    rows=[(r['image'][:4]+'    /    '+r['group'], tiles[r['image']][1]) for r in rails]
    ev.save_board(out/'rail_comparison.jpg',rows,['Photo / bounds','D','D opacity','D0','D0 opacity'],
                  'Fixed rail regions   /   white = opaque   /   0185 excluded from six-view scores',293,200)
    (out/'rail_metrics.json').write_text(json.dumps(controls,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print('Completed',len(cases),'photo positions,',len(rails),'manual annotations')

if __name__=='__main__':
    import torch
    p=argparse.ArgumentParser()
    for flag in ('source','root','out','rails'):
        p.add_argument('--'+flag,type=Path,required=True)
    with torch.no_grad():
        run(p.parse_args())
