"""Offline paired-trace alignment. Not diffusion distillation or model equivalence.
A trace pair must refer to the same operator-reviewed input and condition; independent
source IDs across splits. The learned projection is trained only on training rows.
"""
import hashlib,json,math
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file,save_file
from r7_gpu import read_json


def fit(records,root,*,ridge=.01):
    if not isinstance(records,list) or not 3<=len(records)<=128 or type(ridge) not in (float,int) or not math.isfinite(ridge) or not 1e-6<=ridge<=100:raise ValueError('invalid trace campaign')
    root=Path(root).resolve();groups={k:[] for k in ('train','validation','test')};sources=set();paths=set();hashes=set();dims=None;models=None;total=0
    for r in records:
        if not isinstance(r,dict) or set(r)!={'split','source_id','path','sha256','teacher_id','student_id','alignment_reviewed'} or r['split'] not in groups or r['alignment_reviewed'] is not True:raise ValueError('invalid trace record')
        if any(not isinstance(r[k],str) or not 1<=len(r[k])<=128 for k in ('source_id','teacher_id','student_id')) or r['teacher_id']==r['student_id'] or r['source_id'] in sources:raise ValueError('duplicate source or model identity')
        pair=(r['teacher_id'],r['student_id']);models=pair if models is None else models
        if pair!=models:raise ValueError('mixed model identities')
        p=Path(r['path']);f=root/p
        if p.is_absolute() or '..' in p.parts or not p.parts or any(root.joinpath(*p.parts[:i]).is_symlink() for i in range(1,len(p.parts)+1)) or not f.is_file() or not f.resolve().is_relative_to(root) or f in paths or f.suffix!='.safetensors' or f.stat().st_size>16_000_000:raise ValueError('invalid trace asset')
        total+=f.stat().st_size
        if total>64_000_000:raise ValueError('trace budget exceeded')
        h=hashlib.sha256(f.read_bytes()).hexdigest()
        if h!=r['sha256'] or h in hashes:raise ValueError('trace hash mismatch or duplicate')
        sources.add(r['source_id']);paths.add(f);hashes.add(h);a=load_file(str(f))
        if set(a)!={'student','teacher'}:raise ValueError('invalid trace keys')
        x,y=a['student'],a['teacher']
        if any(z.ndim!=2 or z.dtype!=np.float32 or not 1<=len(z)<=4096 or not 1<=z.shape[1]<=512 or not np.isfinite(z).all() or np.max(np.abs(z))>1e4 for z in (x,y)) or len(x)!=len(y):raise ValueError('invalid paired trace arrays')
        d=(x.shape[1],y.shape[1]);dims=d if dims is None else dims
        if d!=dims:raise ValueError('mixed feature dimensions')
        groups[r['split']].append((x,y))
    if any(not g for g in groups.values()):raise ValueError('missing split')
    def split(k):return tuple(np.concatenate(v).astype(np.float64) for v in zip(*groups[k]))
    x,y=split('train');mx=x.mean(0);my=y.mean(0);xc=x-mx;yc=y-my
    w=np.linalg.solve(xc.T@xc+ridge*np.eye(x.shape[1]),xc.T@yc);b=my-mx@w
    scores={}
    for k in groups:
        a,t=split(k);p=a@w+b;scores[k]={'rows':len(a),'projected_mse':float(np.mean((p-t)**2)),'constant_teacher_mean_mse':float(np.mean((my-t)**2))}
    return {'teacher_id':models[0],'student_id':models[1],'ridge':ridge,'scores':scores,'promotion_allowed':False,'note':'paired representation projection, not verified latent-space interchangeability or generative distillation'}, {'weight':w.astype(np.float32),'bias':b.astype(np.float32)}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('manifest');p.add_argument('output');a=p.parse_args();result,weights=fit(read_json(a.manifest),a.root);out=Path(a.output);out.mkdir(exist_ok=False);save_file(weights,str(out/'projection.safetensors'));(out/'metrics.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
