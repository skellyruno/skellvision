"""Explicit reference-patch memory; no semantic identification or face recognition.
Immutable anchor, finite candidate budget, ambiguity abstention, no self-training.
"""
import math, hashlib
import cv2
import numpy as np


def _patches(x):
    if not isinstance(x,np.ndarray) or x.dtype!=np.uint8 or x.ndim!=4 or x.shape[-1]!=3 or not 1<=len(x)<=4096 or min(x.shape[1:3])<8 or max(x.shape[1:3])>256 or x.size>25_000_000:
        raise ValueError('bounded RGB patches required')
    return x


def descriptor(x):
    x=_patches(x)
    # Signed contrast-normalized luminance + chroma at fixed resolution.
    v=np.stack([cv2.resize(a,(16,16),interpolation=cv2.INTER_AREA) for a in x]).astype(np.float32)/255
    v=v.reshape(len(v),-1);v-=v.mean(1,keepdims=True)
    norm=np.linalg.norm(v,axis=1,keepdims=True)
    return np.divide(v,norm,out=np.zeros_like(v),where=norm>1e-5)


def neural_descriptor(x,net):
    import torch
    x=_patches(x)
    v=np.stack([cv2.resize(a,(32,32),interpolation=cv2.INTER_AREA) for a in x]).astype(np.float32)/255
    with torch.inference_mode():
        chunks=torch.from_numpy(v.transpose(0,3,1,2).copy()).split(128)
        z=torch.cat([net(t) for t in chunks]).cpu().numpy()
    if not np.isfinite(z).all():raise ValueError('invalid embedding')
    return z


def choose(scores,*,threshold=.7,margin=.03):
    s=np.asarray(scores,dtype=np.float64)
    if s.ndim!=1 or not 1<=len(s)<=4096 or not np.isfinite(s).all() or not all(type(v) in (float,int) and math.isfinite(v) and 0<=v<=1 for v in (threshold,margin)):
        raise ValueError('invalid similarity evidence')
    order=np.argsort(-s,kind='stable');first=int(order[0]);gap=float(s[first]-s[order[1]]) if len(s)>1 else None
    accepted=bool(s[first]>=threshold and (gap is None or (gap>0 and gap>=margin)))
    return {'index':first if accepted else None,'similarity':float(s[first]),'margin':gap,'state':'matched' if accepted else 'unobserved'}


class ReferenceMemory:
    def __init__(self,reference,*,encoder=descriptor):
        self._encoder=encoder;self._anchor=_patches(reference).copy();self._anchor.flags.writeable=False
        self.digest=hashlib.sha256(self._anchor.tobytes()).hexdigest()
        self._z=np.asarray(encoder(self._anchor),dtype=np.float32)
        if self._z.ndim!=2 or len(self._z)!=len(self._anchor) or not np.isfinite(self._z).all():raise ValueError('invalid anchor')
        if np.any(np.linalg.norm(self._z,axis=1)<.5):raise ValueError('textureless anchor')
    def match(self,candidates,*,threshold=.7,margin=.03):
        z=np.asarray(self._encoder(_patches(candidates)),dtype=np.float32)
        if z.ndim!=2 or len(z)!=len(candidates) or z.shape[1]!=self._z.shape[1] or not np.isfinite(z).all():raise ValueError('invalid candidates')
        return choose((z@self._z.T).max(1),threshold=threshold,margin=margin)
