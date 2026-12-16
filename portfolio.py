"""SkellVision R2: reusable upstream portfolio and controlled model comparisons."""
from dataclasses import dataclass
import json, math, hashlib, statistics
from pathlib import Path

# Descriptive capability claims from upstream, not locally verified quality results.
MODELS = {
 'wan5b': ('https://github.com/Wan-Video/Wan2.2','Wan-AI/Wan2.2-TI2V-5B',('text','image'), 'native-wan-adapter'),
 'wan-t2v': ('https://github.com/Wan-Video/Wan2.2','Wan-AI/Wan2.2-T2V-A14B',('text',),'workflow-required'),
 'wan-i2v': ('https://github.com/Wan-Video/Wan2.2','Wan-AI/Wan2.2-I2V-A14B',('image',),'workflow-required'),
 'wan-animate': ('https://github.com/Wan-Video/Wan2.2','Wan-AI/Wan2.2-Animate-14B',('animation',),'workflow-required'),
 'ltx25': ('https://github.com/Lightricks/LTX-2','Lightricks/LTX-2.5',('text','image','audio_video'),'workflow-required'),
 'kandinsky-lite': ('https://github.com/kandinskylab/kandinsky-6',None,('text','image','audio_video'),'workflow-required'),
 'kandinsky-pro': ('https://github.com/kandinskylab/kandinsky-6',None,('text','image','audio_video'),'workflow-required'),
 'helios': ('https://github.com/PKU-YuanGroup/Helios','BestWishYsh/Helios-Base',('text','image','video','long_video'),'workflow-required'),
 'hunyuan15': ('https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5','tencent/HunyuanVideo-1.5',('text','image'),'workflow-required'),
 'h3': ('https://github.com/MiniMax-AI/MiniMax-H3','MiniMaxAI/MiniMax-H3',('text','image','audio_video'),'workflow-required'),
}
TOOLS = {'training':'https://github.com/kohya-ss/musubi-tuner','acceleration':'https://github.com/ModelTC/LightX2V','workflow':'https://github.com/Comfy-Org/ComfyUI'}

def finite(n, low, high):
    return type(n) in (float,int) and math.isfinite(n) and low<=n<=high

def eligible(task, installed):
    """No guessing VRAM or quality; only operator-qualified installations are eligible."""
    if task not in {t for v in MODELS.values() for t in v[2]}: raise ValueError('unknown task')
    if not isinstance(installed,dict): raise ValueError('expected installation mapping')
    return sorted(m for m,v in MODELS.items() if task in v[2] and installed.get(m) is True and v[3]!='candidate-check-source')

def _id(s):
    return isinstance(s,str) and bool(s.strip()) and len(s)<=128

def compare(rows, *, budget, baseline, challenger, split='test'):
    """Paired evaluation under a matched compute ceiling. User scores in [0,1].
    Refuse missing pairs, duplicate rows, reused content and mixed scoring protocol.
    Wall time is recorded separately; GPU seconds are caller-measured, not inferred.
    A positive score is descriptive, not a significance or generalization claim.
    """
    if not finite(budget,0.001,1e9) or not _id(baseline) or not _id(challenger) or baseline==challenger or split not in ('validation','test'): raise ValueError('invalid comparison')
    if not isinstance(rows,list) or not rows or len(rows)>100000: raise ValueError('invalid rows')
    table={}; groups={}; digests=set(); protocols=set()
    for r in rows:
        if not isinstance(r,dict): raise ValueError('invalid record')
        for k in ('case','group','model','split','protocol','hardware','task','output_sha256'):
            if not _id(r.get(k)): raise ValueError('missing '+k)
        if r['split'] not in ('train','validation','test'): raise ValueError('invalid split')
        if not isinstance(r['output_sha256'],str) or len(r['output_sha256'])!=64 or any(c not in '0123456789abcdef' for c in r['output_sha256']): raise ValueError('invalid output digest')
        if r['group'] in groups and groups[r['group']]!=r['split']: raise ValueError('group leakage')
        groups[r['group']]=r['split']
        if r['output_sha256'] in digests: raise ValueError('duplicate output')
        digests.add(r['output_sha256'])
        if r['split']!=split or r['model'] not in (baseline,challenger): continue
        if not finite(r.get('gpu_seconds'),0.001,budget) or not finite(r.get('score'),0,1): raise ValueError('budget or score invalid')
        if type(r.get('seed')) is not int or not 0<=r['seed']<2**63: raise ValueError('invalid seed')
        if not _id(r.get('spec')): raise ValueError('missing output spec')
        protocols.add((r['protocol'],r['hardware']))
        key=(r['case'],r['seed'],r['task'],r['spec']); pair=table.setdefault(key,{})
        if r['model'] in pair: raise ValueError('duplicate paired result')
        pair[r['model']]=r
    if not table or len(protocols)!=1 or any(set(p)!={baseline,challenger} for p in table.values()): raise ValueError('incomplete or incompatible comparisons')
    if any(p[baseline]['group']!=p[challenger]['group'] for p in table.values()): raise ValueError('mismatched groups')
    ds=[p[challenger]['score']-p[baseline]['score'] for p in table.values()]
    return {'pairs':len(ds),'mean_delta':statistics.mean(ds),'wins':sum(x>0 for x in ds),'ties':sum(x==0 for x in ds),'losses':sum(x<0 for x in ds),'budget_gpu_seconds':budget,'baseline_mean_gpu_seconds':statistics.mean(p[baseline]['gpu_seconds'] for p in table.values()),'challenger_mean_gpu_seconds':statistics.mean(p[challenger]['gpu_seconds'] for p in table.values()),'protocol':next(iter(protocols))[0],'hardware':next(iter(protocols))[1],'claim':'descriptive paired result only'}

def route(task, installed, validation_rows, *, budget):
    """Choose highest validation mean among measured eligible backends with identical cases.
    Never consumes test scores. Fail closed instead of selecting on incomparable evidence.
    """
    choices=eligible(task,installed)
    if not finite(budget,0.001,1e9): raise ValueError('invalid budget')
    scores={}; keys={}; protocols=set(); groups={}
    for r in validation_rows:
        if not isinstance(r,dict): raise ValueError('invalid record')
        if r.get('split')!='validation' or r.get('task')!=task or r.get('model') not in choices: continue
        if not all(_id(r.get(k)) for k in ('case','spec','protocol','hardware','group')) or type(r.get('seed')) is not int: raise ValueError('invalid validation record')
        if not finite(r.get('score'),0,1) or not finite(r.get('gpu_seconds'),0.001,budget): raise ValueError('invalid validation budget/score')
        protocols.add((r['protocol'],r['hardware']))
        m=r['model']; key=(r['case'],r['seed'],r['spec']); group=groups.setdefault(key,r['group'])
        if group!=r['group'] or key in keys.setdefault(m,set()): raise ValueError('duplicate or mismatched group')
        keys[m].add(key); scores.setdefault(m,[]).append(r['score'])
    if set(scores)!=set(choices) or not scores or len(protocols)!=1 or any(k!=next(iter(keys.values())) for k in keys.values()): raise ValueError('insufficient matched validation evidence')
    means={m:statistics.mean(v) for m,v in scores.items()}
    return {'selected':min(means,key=lambda m:(-means[m],m)),'means':means,'cases':len(next(iter(keys.values()))),'source':'validation-only'}

if __name__=='__main__':
    print(json.dumps({'models':MODELS,'tools':TOOLS},indent=2))
