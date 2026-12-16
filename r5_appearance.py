"""Learned local patch correspondence, not semantic character identification.
Uses only bundled public photographic fixtures; no face recognition or private media.
"""
import json, time
from pathlib import Path
import cv2,numpy as np,torch
from torch import nn
from torch.nn import functional as F
from skimage import data
from safetensors.torch import save_file

class Appearance(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Conv2d(3,16,5,stride=2,padding=2),nn.ReLU(),nn.Conv2d(16,24,3,stride=2,padding=1),nn.ReLU(),nn.Conv2d(24,32,3,stride=2,padding=1),nn.ReLU(),nn.Flatten(),nn.Linear(32*4*4,32))
    def forward(self,x): return F.normalize(self.net(x),dim=-1)

def patches(names,seed,count):
    rng=np.random.default_rng(seed);out=[];queries=[]
    for name in names:
        im=getattr(data,name)()
        if im.ndim==2: im=np.repeat(im[...,None],3,-1)
        im=im.astype(np.float32)/255.
        for _ in range(count):
            size=64;y=int(rng.integers(4,im.shape[0]-size-4));x=int(rng.integers(4,im.shape[1]-size-4))
            dy,dx=rng.integers(-3,4,2);a=im[y:y+size,x:x+size];b=im[y+dy:y+dy+size,x+dx:x+dx+size]
            a=cv2.resize(a,(32,32),interpolation=cv2.INTER_AREA);b=cv2.resize(b,(32,32),interpolation=cv2.INTER_AREA)
            b=np.clip(b*rng.uniform(.7,1.3)+rng.uniform(-.09,.09)+rng.normal(0,.015,b.shape),0,1)
            out.append(a);queries.append(b.astype(np.float32))
    return tuple(torch.from_numpy(np.stack(v).transpose(0,3,1,2).copy()).float() for v in (out,queries))

def baseline(x):
    # Spatial structure and color; contrast-normalized 8x8 patch baseline.
    p=F.avg_pool2d(x,4).flatten(1);p=p-p.mean(1,keepdim=True);return F.normalize(p,dim=-1)

def retrieval(a,b):
    sim=b@a.T; labels=torch.arange(len(a));rank=(sim>sim.diag()[:,None]).sum(1)+1
    # Count ties conservatively; do not inflate degenerate descriptors.
    top=(sim.argmax(1)==labels)&((sim==sim.max(1,keepdim=True).values).sum(1)==1)
    return {'top1':float(top.float().mean()),'mean_rank':float(rank.float().mean()),'queries':len(a)}

def run(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);torch.manual_seed(517);rng=torch.Generator().manual_seed(517)
    train=['coffee','chelsea','rocket','immunohistochemistry'];val=['camera','brick'];test=['grass','gravel','colorwheel','moon']
    a,b=patches(train,11,64);va,vb=patches(val,22,24);ta,tb=patches(test,33,24);net=Appearance();opt=torch.optim.Adam(net.parameters(),lr=.002);start=time.perf_counter();best=None;best_score=-1;history=[]
    for step in range(100):
        idx=torch.randperm(len(a),generator=rng)[:32];z=net(a[idx]);q=net(b[idx]);logits=q@z.T/.1;labels=torch.arange(len(idx));loss=(F.cross_entropy(logits,labels)+F.cross_entropy(logits.T,labels))*.5;opt.zero_grad();loss.backward();opt.step()
        if (step+1)%20==0:
            with torch.no_grad():score=retrieval(net(va),net(vb))['top1']
            history.append({'updates':step+1,'validation_top1':score,'loss':float(loss.detach())})
            if score>best_score:best_score=score;best={k:v.detach().clone() for k,v in net.state_dict().items()}
    net.load_state_dict(best);net.eval()
    with torch.no_grad():
        result={'train_sources':train,'validation_sources':val,'test_sources':test,'train_seed':11,'validation_seed':22,'test_seed':33,'torch':torch.__version__,'train_seconds':time.perf_counter()-start,'history':history,'baseline':retrieval(baseline(ta),baseline(tb)),'learned':retrieval(net(ta),net(tb)),'parameters':sum(x.numel() for x in net.parameters()),'claim':'photographic patch matching under bounded translations and color/noise perturbations only; no face or character identity validation'}
    save_file(best,str(out/'appearance.safetensors'));(out/'metrics.json').write_text(json.dumps(result,indent=2)+'\n');return result

if __name__=='__main__':
    import sys
    print(json.dumps(run(sys.argv[1]),indent=2))
