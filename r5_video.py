"""Bounded, offline temporal refinement and evaluation of decoded video.
No generative model, identity verification, or automatic promotion claim.
"""
import hashlib, math
from pathlib import Path
import cv2
import numpy as np


def check_video(frames):
    if not isinstance(frames,np.ndarray) or frames.dtype!=np.uint8 or frames.ndim!=4 or frames.shape[-1]!=3 or not 2<=len(frames)<=120 or min(frames.shape[1:3])<32 or max(frames.shape[1:3])>1024 or frames.size>80_000_000:
        raise ValueError('expected bounded uint8 RGB video')
    return frames


def decode_video(path, *, limit=24, stride=3, edge=320, start=0):
    if type(limit) is not int or not 2<=limit<=120 or type(stride) is not int or not 1<=stride<=60 or type(edge) is not int or not 32<=edge<=1024 or type(start) is not int or not 0<=start<=100000:
        raise ValueError('invalid decode budget')
    path=Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size>2_000_000_000: raise ValueError('invalid local media')
    cap=cv2.VideoCapture(str(path)); frames=[]
    try:
        fps=cap.get(cv2.CAP_PROP_FPS); w=cap.get(cv2.CAP_PROP_FRAME_WIDTH); h=cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if not all(math.isfinite(x) and x>0 for x in (fps,w,h)) or w*h>16_777_216 or fps>240: raise ValueError('invalid source metadata')
        cap.set(cv2.CAP_PROP_POS_FRAMES,start)
        for i in range(limit*stride):
            ok,bgr=cap.read()
            if not ok: break
            if i%stride: continue
            scale=min(1,edge/max(bgr.shape[:2])); dims=(round(bgr.shape[1]*scale),round(bgr.shape[0]*scale))
            if min(dims)<32: raise ValueError('image too narrow')
            frames.append(cv2.cvtColor(cv2.resize(bgr,dims,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB))
        return check_video(np.asarray(frames)),fps/stride
    finally: cap.release()


def _gray(a): return cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
def spatial(frames):
    return np.stack([cv2.GaussianBlur(f,(3,3),.7) for f in check_video(frames)])


def temporal_features(frames, *, cycle=1.25, residual=26.):
    """Two-sided motion-compensated observation. Uses only original inputs.
    Reject uncertain flow, large photometric changes and likely scene cuts.
    Returns a temporal estimate and support per pixel; no inpainting.
    """
    frames=check_video(frames)
    if not (math.isfinite(cycle) and .1<=cycle<=5 and math.isfinite(residual) and 1<=residual<=100): raise ValueError('invalid gate')
    y,x=np.indices(frames.shape[1:3],dtype=np.float32)
    gray=[cv2.GaussianBlur(_gray(f),(5,5),1.) for f in frames]
    sums=frames.astype(np.float32).copy(); weights=np.ones(frames.shape[:3],np.float32); cuts=0
    for i in range(len(frames)-1):
        a,b=gray[i],gray[i+1]
        # Global mean absolute difference is a conservative cut proxy, not semantic detection.
        if np.mean(cv2.absdiff(a,b))>40: cuts+=1; continue
        f=cv2.calcOpticalFlowFarneback(a,b,None,.5,3,19,3,5,1.2,0)
        r=cv2.calcOpticalFlowFarneback(b,a,None,.5,3,19,3,5,1.2,0)
        for j,k,flow,back in ((i,i+1,f,r),(i+1,i,r,f)):
            X=x+flow[...,0]; Y=y+flow[...,1]
            rev=cv2.remap(back,X,Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            warped=cv2.remap(frames[k],X,Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).astype(np.float32)
            ref=frames[j].astype(np.float32)
            err=np.linalg.norm(flow+rev,axis=-1)
            diff=np.max(np.abs(warped-ref),axis=-1)
            valid=(X>=1)&(Y>=1)&(X<x.shape[1]-2)&(Y<y.shape[0]-2)&(err<cycle)&(diff<residual)
            w=valid.astype(np.float32)*np.maximum(0,1-diff/residual)
            sums[j]+=warped*w[...,None]; weights[j]+=w
    return sums/weights[...,None],weights-1,{'cut_pairs':cuts,'supported_fraction':float(np.mean(weights>1.001))}


def refine(frames, *, alpha=.6, spatial_mix=.2):
    if not all(type(v) in (int,float) and math.isfinite(v) and 0<=v<=1 for v in (alpha,spatial_mix)): raise ValueError('invalid blend')
    frames=check_video(frames); temporal,support,audit=temporal_features(frames)
    base=frames.astype(np.float32); sm=spatial(frames).astype(np.float32)
    # Do not apply temporal correction on unsupported pixels; retain current frame.
    out=base+alpha*(temporal-base)+spatial_mix*(sm-base)*(support>0)[...,None]
    return np.clip(np.rint(out),0,255).astype(np.uint8),audit


def paired_metrics(clean, candidate):
    clean=check_video(clean); candidate=check_video(candidate)
    if clean.shape!=candidate.shape: raise ValueError('shape mismatch')
    a=clean.astype(np.float32)/255.; b=candidate.astype(np.float32)/255.
    mse=float(np.mean((a-b)**2)); motion=float(np.mean(np.abs(np.diff(a,axis=0)-np.diff(b,axis=0))))
    return {'mse':mse,'psnr_db':None if mse==0 else -10*math.log10(mse),'temporal_delta_mae':motion}


def file_digest(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
