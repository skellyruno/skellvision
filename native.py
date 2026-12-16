"""Small original conditional video diffusion experiment; not a foundation model."""
import argparse, json, math, time
from pathlib import Path
import torch
from torch import nn

FRAMES, SIZE, STEPS = 4, 16, 16

def data(n, seed):
    """Independent synthetic clips, conditioned on velocity; no external footage."""
    g = torch.Generator().manual_seed(seed)
    start = torch.rand(n,2,generator=g)*6+4
    v = torch.rand(n,2,generator=g)*2-1
    radius = torch.rand(n,1,1,1,generator=g)*.7+.8
    grid = torch.arange(SIZE).float()
    yy,xx = torch.meshgrid(grid,grid,indexing='ij')
    p = start[:,None,:]+torch.arange(FRAMES)[None,:,None]*v[:,None,:]*1.7
    d = (xx-p[:,:,0,None,None]).square()+(yy-p[:,:,1,None,None]).square()
    return 2*torch.exp(-d/(2*radius.square()))-1,torch.cat([v,(start-7)/3],1)

def prior(c):
    grid=torch.arange(SIZE,device=c.device).float()
    yy,xx=torch.meshgrid(grid,grid,indexing="ij")
    p=c[:,None,2:]*3+7+torch.arange(FRAMES,device=c.device)[None,:,None]*c[:,None,:2]*1.7
    d=(xx-p[:,:,0,None,None]).square()+(yy-p[:,:,1,None,None]).square()
    return 2*torch.exp(-d/(2*1.15**2))-1

class Denoiser(nn.Module):
    def __init__(self, temporal=False, width=24):
        super().__init__()
        self.temporal=temporal
        self.spatial=nn.Sequential(nn.Conv2d(2*FRAMES+5,width,3,padding=1),nn.SiLU(),nn.Conv2d(width,width,3,padding=1),nn.SiLU(),nn.Conv2d(width,FRAMES,3,padding=1))
        if temporal:
            self.motion=nn.Sequential(nn.Conv3d(1,8,(3,3,3),padding=1),nn.SiLU(),nn.Conv3d(8,1,(3,1,1),padding=(1,0,0)))
    def forward(self,x,t,v):
        c=torch.cat([t[:,None],v],1)[:,:,None,None].expand(-1,-1,SIZE,SIZE)
        y=self.spatial(torch.cat([x,c,prior(v)],1))
        return y+self.motion(x[:,None]).squeeze(1) if self.temporal else y

def schedule(device):
    t=torch.arange(1,STEPS+1,device=device)/STEPS
    return (torch.cos((t+.008)/1.008*math.pi/2).square()/math.cos(.008/1.008*math.pi/2)**2).clamp_min(.0001)

def train(temporal,updates,seed,device):
    torch.manual_seed(seed); model=Denoiser(temporal).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.002); a=schedule(device)
    x,v=data(256,seed+100); x,v=x.to(device),v.to(device)
    rng=torch.Generator(device=device).manual_seed(seed+200)
    begin=time.perf_counter()
    for _ in range(updates):
        i=torch.randint(len(x),(16,),generator=rng,device=device)
        t=torch.randint(STEPS,(len(i),),generator=rng,device=device)
        e=torch.randn(x[i].shape,generator=rng,device=device); z=a[t,None,None,None]
        pred=model(z.sqrt()*(x[i]-prior(v[i]))+(1-z).sqrt()*e,t.float()/(STEPS-1),v[i])
        target=x[i]-prior(v[i]); loss=((pred-target).square()*(1+4*((x[i]+1)/2))).mean(); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    if device.startswith('cuda'): torch.cuda.synchronize()
    return model,{'train_seconds':time.perf_counter()-begin,'parameters':sum(p.numel() for p in model.parameters()),'last_loss':float(loss.detach()),'updates':updates}

@torch.no_grad()
def sample(model,v,seed):
    device=v.device; g=torch.Generator(device=device).manual_seed(seed)
    x=torch.randn((len(v),FRAMES,SIZE,SIZE),device=device,generator=g); a=schedule(device)
    for i in reversed(range(STEPS)):
        t=torch.full((len(v),),i/(STEPS-1),device=device)
        clean=model(x,t,v).clamp(-1,1); e=(x-a[i].sqrt()*clean)/(1-a[i]).sqrt()
        x=clean if i==0 else a[i-1].sqrt()*clean+(1-a[i-1]).sqrt()*e
    return (x+prior(v)).clamp(-1,1)

@torch.no_grad()
def score(x,v):
    # Center of brightness is only a synthetic motion proxy, not a perceptual metric.
    w=((x+1)/2).clamp(0,1).pow(3); mass=w.sum((-1,-2)); grid=torch.arange(SIZE,device=x.device)
    cx=(w*grid[None,None,None,:]).sum((-1,-2))/mass.clamp_min(1e-8)
    cy=(w*grid[None,None,:,None]).sum((-1,-2))/mass.clamp_min(1e-8)
    velocity=torch.stack([cx[:,-1]-cx[:,0],cy[:,-1]-cy[:,0]],1)/(FRAMES-1)
    return {'motion_mae':float((velocity-v[:,:2]*1.7).abs().mean()),'foreground_mass':float(mass.mean()),'frame_delta':float((x[:,1:]-x[:,:-1]).abs().mean()),'finite':bool(torch.isfinite(x).all())}

def compress(model):
    """Symmetric int8 checkpoint storage; inference still uses float32."""
    result={}; raw=packed=0
    for k,v in model.state_dict().items():
        raw+=v.numel()*v.element_size(); scale=max(float(v.abs().max())/127,1e-12)
        q=(v/scale).round().clamp(-127,127).to(torch.int8).cpu(); packed+=q.numel()+8
        result[k]=(q,scale)
    return result,{'float_bytes':raw,'int8_payload_bytes':packed}

def restore(model,packed):
    model.load_state_dict({k:q.float()*s for k,(q,s) in packed.items()}); return model

def experiment(out,updates=180,seed=73,device='cpu'):
    if not 1<=updates<=100000: raise ValueError('updates out of range')
    torch.set_num_threads(2); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    truth,v=data(32,seed+9000); v=v.to(device); report={'device':device,'seed':seed,'torch':torch.__version__,'sample_steps':STEPS,'objective':'motion-prior residual x0 prediction','holdout_count':len(v),'models':{},'synthetic_oracle':score(truth.to(device),v),'analytic_prior':score(prior(v),v)}
    for name,temporal in [('spatial',False),('hybrid',True)]:
        model,stats=train(temporal,updates,seed,device); model.eval(); x=sample(model,v,seed+9100)
        stats.update(score(x,v)); stats['paired_pixel_mae']=float((x-truth.to(device)).abs().mean()); stats['prior_paired_pixel_mae']=float((prior(v)-truth.to(device)).abs().mean()); packed,storage=compress(model); quant=restore(Denoiser(temporal),packed).to(device).eval(); q=sample(quant,v,seed+9100)
        stats.update(storage); stats['int8_restore_sample_mae']=float((x-q).abs().mean()); stats['int8_restored_metrics']=score(q,v)
        from safetensors.torch import save_file
        save_file({k:t.detach().cpu().contiguous() for k,t in model.state_dict().items()},str(out/(name+'.safetensors')))
        from PIL import Image
        frames=[Image.fromarray(((f.detach().cpu().clamp(-1,1)+1)*127.5).byte().numpy()).resize((256,256),Image.Resampling.NEAREST) for f in x[0]]
        frames[0].save(out/(name+'.gif'),save_all=True,append_images=frames[1:],duration=200,loop=0)
        report['models'][name]=stats
    (out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n'); return report

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='evidence'); p.add_argument('--updates',type=int,default=180); p.add_argument('--seed',type=int,default=73); p.add_argument('--device',choices=['cpu','cuda'],default='cpu'); a=p.parse_args(); print(json.dumps(experiment(a.out,a.updates,a.seed,a.device),indent=2))
