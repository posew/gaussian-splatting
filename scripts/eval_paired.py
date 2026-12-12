"""Evaluate freshly loaded PLYs on the exact holdout cameras. Run with PYTHONPATH=."""
import hashlib,json,sys,shutil,math
from pathlib import Path
import numpy as np
import cv2 as cv
from PIL import Image
import torch
from types import SimpleNamespace
from gaussian_renderer import render
from scene.gaussian_model import GaussianModel
from scene.cameras import MiniCam
from utils.graphics_utils import getProjectionMatrix
from render import SPARSE_ADAM_AVAILABLE
cv.setNumThreads(1)
def save(path,arr):
    assert cv.imwrite(str(path),arr,[cv.IMWRITE_PNG_COMPRESSION,4])
    if path.stat().st_size>=4_900_000:raise ValueError(path)
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def camera(view,w,h):
    matrix=np.eye(4,dtype=np.float32)
    matrix[:3,:3]=np.asarray(view['rotation']).T
    matrix[:3,3]=-matrix[:3,:3]@view['position']
    matrix=torch.from_numpy(matrix).T.cuda()
    ax=2*math.atan(view['width']/(2*view['fx']))
    ay=2*math.atan(view['height']/(2*view['fy']))
    projection=getProjectionMatrix(.01,100.,ax,ay).T.cuda()
    return MiniCam(w,h,ay,ax,.01,100.,matrix,matrix@projection)
@torch.no_grad()
def evaluate(root,group):
    protocol=json.loads((root/'protocol.json').read_text())
    out=root/'runs'/group
    folder=root/'report'/group
    folder.mkdir(parents=True,exist_ok=True)
    infile=out/'point_cloud/iteration_5000/point_cloud.ply'
    signature=digest(infile)
    assert signature==(out/'complete').read_text().split()[0]
    assert digest(out/'cameras.json')==digest(root/'runs/D/cameras.json')
    cameras={r['img_name']:r for r in json.loads((out/'cameras.json').read_text())}
    assert sorted(cameras)[::8]==protocol['test']
    model=GaussianModel(3)
    model.load_ply(str(infile))
    xyz=model.get_xyz
    for t in [xyz,model.get_scaling,model.get_rotation,model.get_features,model.get_opacity]:assert torch.isfinite(t).all()
    pipe=SimpleNamespace(convert_SHs_python=False,compute_cov3D_python=False,debug=False,antialiasing=False)
    meta={'sha256':signature,'count':len(xyz),'cameras_sha256':digest(out/'cameras.json'),'test':{}}
    black=torch.zeros(3,device='cuda')
    w,h=protocol['size']
    for n in protocol['test']:
        c=camera(cameras[n],w,h)
        x=render(c,model,pipe,black,separate_sh=SPARSE_ADAM_AVAILABLE)['render']
        z=xyz@c.world_view_transform[:3,2]+c.world_view_transform[3,2]
        assert torch.max(z)<16.
        values=torch.stack([torch.ones_like(z),z.clamp(min=0)/16,torch.zeros_like(z)],1)
        a,b,_=render(c,model,pipe,black,override_color=values)['render']
        depth=torch.where(a>.001,16*b/a.clamp_min(.001),torch.zeros_like(a))
        assert torch.isfinite(x).all() and torch.isfinite(depth).all() and torch.isfinite(a).all()
        photo=np.asarray(Image.open(root/'scene/images'/n).convert('RGB').resize((w,h)))
        rgb=x.permute(1,2,0).cpu().numpy()
        score=-10*np.log10(np.mean((rgb-photo.astype('f')/255)**2))
        meta['test'][n]={'psnr_black':float(score),'opacity':float(a.mean())}
        tag=n[:-4]+'_'+group
        save(folder/(tag+'.png'),cv.cvtColor(np.rint(rgb*255).astype('B'),cv.COLOR_RGB2BGR))
        save(folder/(tag+'_alpha.png'),np.rint(a.cpu().numpy()*255).astype('B'))
        if root.name=='coral':save(folder/(tag+'_z.png'),np.rint(depth.cpu().numpy()*4000).astype('uint16'))
    meta['psnr_black']=float(np.mean([t['psnr_black'] for t in meta['test'].values()]))
    for name in ('repro.txt','cfg_args','train.log','complete'):
        shutil.copy2(out/name,folder/name)
    (folder/'meta.json').write_text(json.dumps(meta,indent=2))
    print(root.name,group,len(xyz),meta['psnr_black'])
    with (folder/'checks.txt').open('w') as checks:
        for f in sorted(folder.glob('*')):
            if f.name!='checks.txt':
                assert f.stat().st_size<4_900_000
                print(digest(f),f.name,sep='  ',file=checks)
if __name__=='__main__':
    for tag in sys.argv[2:]:evaluate(Path(sys.argv[1]),tag)
