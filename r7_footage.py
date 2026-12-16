"""Independent local footage audit; no downloads or publication.
The operator supplies rights-reviewed camera footage and expected SHA256.
"""
import argparse,json
from pathlib import Path
import numpy as np,torch
from safetensors.torch import load_file
from r5_video import decode_video,file_digest,paired_metrics,spatial,refine
from r6_adaptive import Gate,apply
from r7_gpu import read_json


def audit(root,records,gate_path,width):
    root=Path(root).resolve()
    if not isinstance(records,list) or not 1<=len(records)<=32 or type(width) is not int or width not in (4,8,16):raise ValueError('invalid footage audit')
    seen=set();sources=set();hashes=set();rows=[]
    net=Gate(width);net.load_state_dict(load_file(str(gate_path)));net.eval();torch.set_num_threads(1)
    for r in records:
        if not isinstance(r,dict) or set(r)!={'source_id','path','sha256','rights_reviewed','camera_capture','start'} or r['rights_reviewed'] is not True or r['camera_capture'] is not True or not isinstance(r['source_id'],str) or not r['source_id'] or r['source_id'] in sources:raise ValueError('invalid or repeated source')
        p=Path(r['path']);f=root/p
        if p.is_absolute() or '..' in p.parts or not p.parts or any((root.joinpath(*p.parts[:i])).is_symlink() for i in range(1,len(p.parts)+1)) or not f.is_file() or not f.resolve().is_relative_to(root) or f in seen:raise ValueError('unsafe media path')
        h=file_digest(f)
        if h!=r['sha256'] or h in hashes:raise ValueError('asset hash mismatch or duplicate')
        seen.add(f);sources.add(r['source_id']);hashes.add(h)
        clean,fps=decode_video(f,start=r['start'],limit=12,edge=192,stride=2)
        rng=np.random.default_rng(707+len(rows));noisy=np.clip(np.rint(clean.astype(np.float32)+rng.normal(0,7,clean.shape)),0,255).astype(np.uint8)
        candidates={'input':noisy,'spatial':spatial(noisy),'r5':refine(noisy)[0],'r6':apply(net,noisy)}
        rows.append({'source_id':r['source_id'],'sha256':h,'frames':len(clean),'fps':fps,'scores':{k:paired_metrics(clean,v) for k,v in candidates.items()}})
    return {'records':rows,'gate_sha256':file_digest(gate_path),'camera_capture_attested_by_operator':True,'note':'Injected-noise restoration, not generation. Provenance and independence require human verification. No promotion.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('manifest');p.add_argument('gate');p.add_argument('--width',type=int,required=True);a=p.parse_args();print(json.dumps(audit(a.root,read_json(a.manifest),a.gate,a.width),indent=2))
