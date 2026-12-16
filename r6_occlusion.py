"""Occlusion-aware bounded refinement, with explicit validity and independent motion fixtures."""
import cv2,numpy as np
from r5_video import check_video,spatial,paired_metrics

def observations(frames):
    frames=check_video(frames);t,h,w,_=frames.shape
    yy,xx=np.indices((h,w),dtype=np.float32); base=frames.astype(np.float32);gray=[cv2.cvtColor(f,cv2.COLOR_RGB2GRAY) for f in frames]
    sums=base.copy();weights=np.ones((t,h,w),np.float32);support=np.zeros_like(weights)
    for i in range(t-1):
        a,b=gray[i:i+2]
        if np.mean(cv2.absdiff(a,b))>40:continue
        flows=[cv2.calcOpticalFlowFarneback(p,q,None,.5,3,19,3,5,1.2,0) for p,q in ((a,b),(b,a))]
        for j,k,f,r in ((i,i+1,*flows),(i+1,i,*flows[::-1])):
            X=xx+f[...,0];Y=yy+f[...,1]
            back=cv2.remap(r,X,Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            warp=cv2.remap(base[k],X,Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            err=np.linalg.norm(f+back,axis=2);diff=np.max(np.abs(warp-base[j]),axis=2)
            # Flow discontinuities often mark disocclusion; reject rather than hallucinate.
            grad=np.maximum(np.linalg.norm(np.diff(f,axis=1,prepend=f[:,:1]),axis=2),np.linalg.norm(np.diff(f,axis=0,prepend=f[:1]),axis=2))
            valid=(X>=1)&(X<w-2)&(Y>=1)&(Y<h-2)&(err<.8)&(diff<24)&(grad<.75)
            valid=cv2.erode(valid.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
            texture=cv2.cornerMinEigenVal(gray[j],5,3)
            confidence=np.clip(texture/.001,0,1)*np.clip(1-err/.8,0,1)*np.clip(1-diff/24,0,1)*valid
            sums[j]+=warp*confidence[...,None];weights[j]+=confidence;support[j]+=valid
    delta=sums/weights[...,None]-base
    return base,delta,weights-1,support

def blend(frames,alpha=1.):
    if not np.isfinite(alpha) or not 0<=alpha<=2:raise ValueError('invalid alpha')
    base,delta,confidence,support=observations(frames)
    out=np.clip(np.rint(base+alpha*delta),0,255).astype(np.uint8)
    return out,{'supported_fraction':float(np.mean(confidence>1e-3)),'mean_weight':float(confidence.mean())}

def fixture(photo,foreground,seed):
    """Known independently moving layers, photograph textures, not natural captured footage."""
    rng=np.random.default_rng(seed)
    def rgb(x):
        if x.dtype==np.bool_:x=x.astype(np.uint8)*255
        if x.dtype!=np.uint8:raise ValueError("expected uint8 or binary photo")
        return np.repeat(x[...,None],3,-1) if x.ndim==2 else x[...,:3]
    bg=cv2.resize(rgb(photo),(160,112));fg=cv2.resize(rgb(foreground),(36,44));frames=[];masks=[]
    for t in range(12):
        frame=cv2.warpAffine(bg,np.float32([[1,0,-t*.55],[0,1,t*.25]]),(160,112),borderMode=cv2.BORDER_REFLECT)
        x=20+t*6;y=25;mask=np.zeros((112,160),bool);mask[y:y+44,x:x+36]=True;frame[y:y+44,x:x+36]=fg;frames.append(frame);masks.append(mask)
    clean=np.stack(frames);mask=np.stack(masks);edges=np.stack([cv2.dilate((m^p).astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool) for m,p in zip(mask,np.concatenate((mask[:1],mask[:-1])))])
    noisy=np.clip(np.rint(clean.astype(np.float32)+rng.normal(0,7,clean.shape)),0,255).astype(np.uint8)
    return clean,noisy,edges

def compare(clean,noisy,edges):
    from r5_video import refine
    result,audit=blend(noisy);old,_=refine(noisy);out={}
    for name,clip in [('identity',noisy),('r5',old),('spatial',spatial(noisy)),('r6',result)]:
        error=(clean.astype(np.float32)-clip.astype(np.float32))/255
        out[name]=paired_metrics(clean,clip)|{'occlusion_boundary_mse':float(np.mean(error[edges]**2))}
    return out,audit,result
