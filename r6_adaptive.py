"""Learn bounded confidence-conditioned restoration on photographic layers.
No real generated-video, identity, or general physical-dynamics qualification.
"""
import json,sys
from pathlib import Path
import numpy as np,cv2,torch
from torch import nn
from skimage import data
from safetensors.torch import save_file
from r5_video import spatial,temporal_features,refine,paired_metrics,decode_video,file_digest
from r6_occlusion import observations,fixture,blend

class Gate(nn.Module):
    def __init__(self,width=8):
        super().__init__();self.net=nn.Sequential(nn.Linear(5,width),nn.ReLU(),nn.Linear(width,4))
    def forward(self,x):return torch.softmax(self.net(x),dim=-1)

def candidates(noisy):
    from r5_video import check_video
    check_video(noisy)
    if noisy.size>6_000_000:raise ValueError("adaptive candidate memory budget exceeded")
    a=noisy.astype(np.float32)/255; t,s,_=temporal_features(noisy);_,d,c,_=observations(noisy)
    # Each candidate preserves bounds; learned mixture is convex per pixel.
    choices=np.stack((a,spatial(noisy)/255.,t/255.,np.clip(a+d/255.,0,1)),axis=-2).astype(np.float32)
    gray=np.stack([cv2.cvtColor(f,cv2.COLOR_RGB2GRAY) for f in noisy]);tex=np.stack([cv2.cornerMinEigenVal(g,5,3) for g in gray]);
    feats=np.stack((np.clip(tex*200,0,1),np.clip(s/2,0,1),np.clip(c/2,0,1),np.clip(np.mean(abs(choices[...,1,:]-a),axis=-1)*10,0,1),np.clip(np.mean(abs(choices[...,2,:]-a),axis=-1)*10,0,1)),axis=-1).astype(np.float32)
    return feats,choices

def tensors(clean,noisy,seed):
    x,v=candidates(noisy);x=x.reshape(-1,5);v=v.reshape(-1,4,3);y=clean.reshape(-1,3).astype(np.float32)/255
    idx=np.random.default_rng(seed).choice(len(x),min(len(x),18000),replace=False);return tuple(torch.from_numpy(z[idx]) for z in (x,v,y))

def apply(net,noisy):
    x,v=candidates(noisy);shape=noisy.shape;out=[]
    with torch.inference_mode():
        for f,c in zip(torch.from_numpy(x.reshape(-1,5)).split(65536),torch.from_numpy(v.reshape(-1,4,3)).split(65536)):
            out.append((net(f)[...,None]*c).sum(-2).numpy())
    return np.clip(np.rint(np.concatenate(out).reshape(shape)*255),0,255).astype(np.uint8)

def run(root,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);cv2.setNumThreads(1)
    train=[('astronaut','coffee'),('chelsea','rocket'),('brick','camera')];val=[('grass','gravel'),('moon','colorwheel')];test=[('coins','page'),('hubble_deep_field','horse'),('text','clock'),('cell','retina')]
    def samples(pairs,seed):return [fixture(getattr(data,a)(),getattr(data,b)(),seed+i) for i,(a,b) in enumerate(pairs)]
    tr=samples(train,960);va=samples(val,970);te=samples(test,980)
    batches=[tensors(a,b,960+i) for i,(a,b,_) in enumerate(tr)];x,c,y=map(torch.cat,zip(*batches));batches=[tensors(a,b,970+i) for i,(a,b,_) in enumerate(va)];vx,vc,vy=map(torch.cat,zip(*batches));scores=[];states={}
    for width in (4,8,16):
        torch.manual_seed(960);g=torch.Generator().manual_seed(960);net=Gate(width);opt=torch.optim.Adam(net.parameters(),lr=.01);best=float('inf')
        for i in range(180):
            idx=torch.randint(len(x),(1024,),generator=g);loss=((net(x[idx])[...,None]*c[idx]).sum(-2)-y[idx]).square().mean();opt.zero_grad();loss.backward();opt.step()
            if (i+1)%30==0:
                with torch.no_grad():score=float(((net(vx)[...,None]*vc).sum(-2)-vy).square().mean())
                if score<best:best=score;states[width]={k:t.detach().clone() for k,t in net.state_dict().items()}
        scores.append({'width':width,'validation_mse':best})
    winner=min(scores,key=lambda x:x['validation_mse'])['width'];net=Gate(winner);net.load_state_dict(states[winner]);save_file(states[winner],str(out/'gate.safetensors'))
    result={'train':train,'validation':val,'test':test,'candidates':scores,'winner':winner,'layered':{},'encoded':{},'note':'All layered sequences are synthetic transforms of distinct photo sources per split. Encoded rendered fixtures reused from earlier experiments. No foundation model or cinematic generalization claim.'}
    for (a,b),(clean,noisy,mask) in zip(test,te):
        rows={}
        for name,clip in [('noisy',noisy),('spatial',spatial(noisy)),('r5',refine(noisy)[0]),('r6_fixed',blend(noisy)[0]),('learned',apply(net,noisy))]:
            err=(clean.astype(np.float32)-clip.astype(np.float32))/255;rows[name]=paired_metrics(clean,clip)|{'boundary_mse':float(np.mean(err[mask]**2))}
        result['layered'][a+'-'+b]=rows
    for i,name in enumerate(('a.mp4','b.mp4','world.mp4')):
        path=Path(root)/name;clean,fps=decode_video(path,limit=12,stride=3,edge=192,start=90);rng=np.random.default_rng(990+i);noisy=np.clip(np.rint(clean.astype(np.float32)+rng.normal(0,7,clean.shape)),0,255).astype(np.uint8)
        result['encoded'][name]={'sha256':file_digest(path),'fps':fps,'scores':{k:paired_metrics(clean,v) for k,v in [('noisy',noisy),('spatial',spatial(noisy)),('r5',refine(noisy)[0]),('learned',apply(net,noisy))]}}
    (out/'metrics.json').write_text(json.dumps(result,indent=2)+'\n');return result
if __name__=='__main__':print(json.dumps(run(sys.argv[1],sys.argv[2]),indent=2))
