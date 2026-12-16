"""Bounded local optical-flow qualification and hardware/IPC contracts."""
import hashlib,json,math,re
from pathlib import Path
import cv2
import numpy as np

def flow_pair(a,b):
    a,b=np.asarray(a),np.asarray(b)
    if a.shape!=b.shape or a.ndim!=2 or a.dtype!=np.uint8 or b.dtype!=np.uint8 or min(a.shape)<32 or max(a.shape)>2048: raise ValueError('expected equal uint8 grayscale frames, 32–2048 px')
    f=cv2.calcOpticalFlowFarneback(a,b,None,.5,4,21,4,7,1.5,0)
    rev=cv2.calcOpticalFlowFarneback(b,a,None,.5,4,21,4,7,1.5,0)
    y,x=np.indices(a.shape,dtype=np.float32); X=x+f[...,0]; Y=y+f[...,1]
    back=cv2.remap(rev,X,Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    err=np.linalg.norm(f+back,axis=2)
    texture=cv2.cornerMinEigenVal(a,blockSize=5,ksize=3)
    supported=(X>=1)&(X<a.shape[1]-2)&(Y>=1)&(Y<a.shape[0]-2)&(texture>1e-4)&(err<1.)
    count=int(supported.sum())
    return {'coverage':count/a.size,'count':count,'median_xy':np.median(f[supported],axis=0).tolist() if count else None,'cycle_error':float(np.median(err[supported])) if count else None}

def motion_audit(frames):
    if not isinstance(frames,np.ndarray) or frames.ndim!=3 or not 3<=len(frames)<=120 or frames.size>64_000_000: raise ValueError('bounded grayscale video required')
    pairs=[flow_pair(a,b) for a,b in zip(frames[:-1],frames[1:])]
    v=[p['median_xy'] for p in pairs]
    return {'pairs':pairs,'global_acceleration_proxy':np.diff(np.asarray(v),axis=0).tolist() if all(x is not None for x in v) else None,'physical_validation':False}

def hardware_plan():
    import torch
    if not torch.cuda.is_available(): return {'device':'cpu','pretrained_allowed':False,'precision':'float32','reason':'no CUDA; native research only'}
    free,total=torch.cuda.mem_get_info(); gib=free/2**30
    return {'device':'cuda','free_gib':gib,'total_gib':total/2**30,'precision':'bfloat16' if torch.cuda.is_bf16_supported() else 'float16','pretrained_allowed':False,'suggestion':'verify exact model memory via controlled run; consider offload or quantized backend' if gib<24 else 'qualify locally before promotion'}

def decode_intent(raw):
    """Read-only transport contract; never executes commands or calls a network."""
    if not isinstance(raw,bytes) or not 1<=len(raw)<=65536: raise ValueError('bounded bytes required')
    def unique(pairs):
        d={}
        for k,v in pairs:
            if k in d: raise ValueError('duplicate key')
            d[k]=v
        return d
    def bad_constant(x): raise ValueError('nonfinite JSON')
    obj=json.loads(raw.decode('utf-8'),object_pairs_hook=unique,parse_constant=bad_constant)
    if not isinstance(obj,dict) or set(obj)!={'schema','shot','prompt','references','network_allowed','paid_generation_allowed'} or type(obj['schema']) is not int or obj['schema']!=1 or obj['network_allowed'] is not False or obj['paid_generation_allowed'] is not False: raise ValueError('invalid intent or permission')
    if not isinstance(obj['shot'],str) or not re.fullmatch('[A-Za-z0-9_-]{1,64}',obj['shot']) or not isinstance(obj['prompt'],str) or not 1<=len(obj['prompt'])<=8192: raise ValueError('invalid shot or prompt')
    if not isinstance(obj['references'],dict) or len(obj['references'])>32: raise ValueError('invalid references')
    for k,v in obj['references'].items():
        if not re.fullmatch('[A-Za-z0-9_-]{1,64}',k) or not isinstance(v,dict) or set(v)!={'sha256','description'} or not isinstance(v['sha256'],str) or not re.fullmatch('[a-f0-9]{64}',v['sha256']) or not isinstance(v['description'],str) or not 1<=len(v['description'])<=4096: raise ValueError('invalid reference')
    return obj
