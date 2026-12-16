"""Reference-conditioned latent motion research, synthetic only."""
import torch
from torch import nn
import torch.nn.functional as F
SIZE=32

def warp(ref,motion):
    b,_,h,w=ref.shape; f=motion.shape[1]
    theta=torch.eye(2,3,device=ref.device,dtype=ref.dtype).expand(b*f,-1,-1).clone()
    theta[:,:,2]=(-2*motion/ref.new_tensor([w,h])).reshape(-1,2)
    src=ref[:,None].expand(-1,f,-1,-1,-1).reshape(b*f,1,h,w)
    return F.grid_sample(src,F.affine_grid(theta,src.shape,align_corners=False),align_corners=False).reshape(b,f,h,w)

def corpus(n,seed):
    g=torch.Generator().manual_seed(seed); grid=torch.arange(SIZE,dtype=torch.float32)
    yy,xx=torch.meshgrid(grid,grid,indexing='ij')
    amp=torch.rand(n,1,1,generator=g)*.8+.2; radius=torch.rand(n,1,1,generator=g)*2+2
    ref=(amp*torch.exp(-((xx-15.5)**2+(yy-15.5)**2)/(2*radius.square()))).unsqueeze(1)
    v=torch.rand(n,2,generator=g)*3-1.5; a=torch.rand(n,2,generator=g)*.6-.3
    t=torch.arange(5,dtype=torch.float32)[None,:,None]; motion=t*v[:,None]+.5*t.square()*a[:,None]
    return ref,motion,warp(ref,motion)*(1-.025*t[...,0,None,None])

class ReferenceLatent(nn.Module):
    def __init__(self,temporal=False):
        super().__init__(); self.temporal=temporal
        self.encoder=nn.Sequential(nn.Conv2d(1,8,3,2,1),nn.SiLU(),nn.Conv2d(8,8,3,2,1))
        self.decoder=nn.Sequential(nn.ConvTranspose2d(8,8,4,2,1),nn.SiLU(),nn.ConvTranspose2d(8,1,4,2,1))
        self.condition=nn.Linear(3,8)
        self.refine=nn.Conv3d(8,8,(3,1,1),padding=(1,0,0)) if temporal else nn.Identity()
    def forward(self,ref,motion):
        b,f,_=motion.shape; z=self.encoder(ref); _,c,h,w=z.shape
        theta=torch.eye(2,3,device=z.device,dtype=z.dtype).expand(b*f,-1,-1).clone(); theta[:,:,2]=(-2*motion/SIZE).reshape(-1,2)
        src=z[:,None].expand(-1,f,-1,-1,-1).reshape(b*f,c,h,w)
        moved=F.grid_sample(src,F.affine_grid(theta,src.shape,align_corners=False),align_corners=False)
        t=torch.linspace(0,1,f,device=z.device).expand(b,f)
        cond=self.condition(torch.cat((motion/SIZE,t[...,None]),-1)).reshape(b*f,c,1,1)
        a=(moved+cond).reshape(b,f,c,h,w).transpose(1,2)
        if self.temporal: a=a+self.refine(a)
        residual=self.decoder(a.transpose(1,2).reshape(b*f,c,h,w)).reshape(b,f,SIZE,SIZE)
        base=warp(ref,motion)
        return (base*(1+.2*residual.tanh())).clamp(0,1)

@torch.no_grad()
def evaluate(model,seed):
    ref,motion,target=corpus(64,seed); pred=model(ref,motion)
    return {'mae':float((pred-target).abs().mean()),'motion_delta_mae':float((pred.diff(dim=1)-target.diff(dim=1)).abs().mean()),'finite':bool(torch.isfinite(pred).all())}
