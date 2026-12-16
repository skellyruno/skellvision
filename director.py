"""Bounded local scene memory, continuity QA and beat-aligned shot planning."""
import hashlib, json, math, re
from pathlib import Path
import numpy as np

def ident(s):
    if not isinstance(s,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',s): raise ValueError('invalid identifier')
    return s

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def qualify_manifest(root, records):
    """Content-addressed installation evidence, not proof a model executes."""
    root=Path(root).resolve(); seen=set()
    if not isinstance(records,list) or not 1<=len(records)<=10000: raise ValueError('invalid manifest')
    for r in records:
        if not isinstance(r,dict) or set(r)!={'path','sha256'}: raise ValueError('invalid record')
        p=Path(r['path']); f=root/p
        if p.is_absolute() or '..' in p.parts or not p.parts or str(p) in seen or any((root.joinpath(*p.parts[:i])).is_symlink() for i in range(1,len(p.parts)+1)) or not f.is_file() or not f.resolve().is_relative_to(root): raise ValueError('unsafe file')
        if sha256(f)!=r['sha256']: raise ValueError('hash mismatch')
        seen.add(str(p))
    return {'verified_files':len(seen),'execution_qualified':False}

class SceneMemory:
    """Versioned, local-only immutable character reference records."""
    def __init__(self): self.characters={}
    def remember(self,character,reference_sha256,description):
        ident(character)
        if not isinstance(reference_sha256,str) or not re.fullmatch('[0-9a-f]{64}',reference_sha256) or not isinstance(description,str) or not 1<=len(description)<=4096: raise ValueError('invalid reference')
        r={'sha256':reference_sha256,'description':description}
        if character in self.characters and self.characters[character]!=r: raise ValueError('immutable reference; use a new version id')
        if character not in self.characters and len(self.characters)>=256: raise ValueError('memory limit')
        self.characters[character]=r
    def snapshot(self): return json.dumps({'schema':1,'characters':self.characters},sort_keys=True,ensure_ascii=True)
    @classmethod
    def load(cls,text):
        if not isinstance(text,str) or len(text)>1500000: raise ValueError('invalid snapshot')
        data=json.loads(text)
        if not isinstance(data,dict) or set(data)!={'schema','characters'} or data['schema']!=1 or not isinstance(data['characters'],dict): raise ValueError('invalid schema')
        result=cls()
        for k,v in data['characters'].items():
            if not isinstance(v,dict) or set(v)!={'sha256','description'}: raise ValueError('invalid reference')
            result.remember(k,v['sha256'],v['description'])
        return result
    def intent(self,shot,characters,prompt):
        ident(shot)
        if not isinstance(characters,list) or len(characters)>32 or not isinstance(prompt,str) or not 1<=len(prompt)<=8192: raise ValueError('invalid shot')
        return {'schema':1,'shot':shot,'prompt':prompt,'references':{ident(k):dict(self.characters[k]) for k in characters},'network_allowed':False,'paid_generation_allowed':False}

def beat_candidates(samples,rate):
    """Energy-onset candidates, not a semantic music or beat tracker."""
    x=np.asarray(samples,dtype=np.float64)
    if type(rate) is not int or not 8000<=rate<=192000 or x.ndim!=1 or len(x)>rate*600 or not np.isfinite(x).all() or np.max(np.abs(x),initial=0)>1: raise ValueError('invalid audio')
    hop=max(1,rate//100); n=len(x)//hop
    if n<3:return []
    e=np.sqrt(np.mean(x[:n*hop].reshape(n,hop)**2,axis=1)); d=np.maximum(0,np.diff(e,prepend=e[0])); threshold=max(.015,float(np.median(d)+4*np.median(np.abs(d-np.median(d)))))
    hits=[]
    for i in range(1,len(d)-1):
        if d[i]>=threshold and d[i]>=d[i-1] and d[i]>d[i+1] and (not hits or i*hop/rate-hits[-1]>=.18):hits.append(i*hop/rate)
    return hits

def shots(duration,beats=(),target=6.,overlap=.5):
    """Plan arbitrarily long projects using bounded shots; not generation."""
    if not all(type(v) in (int,float) and math.isfinite(v) for v in (duration,target,overlap)) or not 0<duration<=3600 or not 2<=target<=15 or not 0<=overlap<1: raise ValueError('invalid duration')
    beats=list(beats)
    if len(beats)>100000 or any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=duration for v in beats):raise ValueError('invalid onsets')
    beats=sorted(set(beats)); out=[]; start=0.
    while start<duration:
        goal=min(duration,start+target); near=[b for b in beats if start+2<=b<duration and abs(b-goal)<=.4] if goal<duration else []
        end=min(near,key=lambda b:(abs(b-goal),b)) if near else goal
        out.append({'id':f'shot-{len(out)+1:04d}','start':start,'end':end,'context_start':max(0,start-overlap)})
        start=end
    return out

def motion_metrics(frames):
    """Brightness and frame differences; low movement alone is not quality."""
    x=np.asarray(frames,dtype=np.float32)
    if x.ndim!=3 or not 3<=len(x)<=512 or not 1<=x.shape[1]<=2048 or not 1<=x.shape[2]<=2048 or x.size>64_000_000 or not np.isfinite(x).all() or x.min()<0 or x.max()>1:raise ValueError('invalid frames')
    d=np.diff(x,axis=0); return {'motion':float(np.mean(np.abs(d))),'temporal_acceleration':float(np.mean(np.abs(np.diff(d,axis=0)))),'exposure_jump':float(np.max(np.abs(np.diff(x.mean((1,2))))))}

def repair_exposure(frames,max_shift=.04):
    """Conservative exposure-only correction; no geometry/physics claim."""
    before=motion_metrics(frames); x=np.asarray(frames,dtype=np.float32); m=x.mean((1,2)); target=m.copy(); target[1:-1]=(m[:-2]+2*m[1:-1]+m[2:])/4
    if type(max_shift) not in (float,int) or not math.isfinite(max_shift) or not 0<=max_shift<=.1:raise ValueError('invalid max shift')
    y=np.clip(x+np.clip(target-m,-max_shift,max_shift)[:,None,None],0,1); after=motion_metrics(y)
    # Reject correction if measured flicker or temporal acceleration increases.
    accepted=after['exposure_jump']<=before['exposure_jump']+1e-7 and after['temporal_acceleration']<=before['temporal_acceleration']+1e-7
    return (y if accepted else x.copy()),{'accepted':bool(accepted),'before':before,'after':after if accepted else before}
