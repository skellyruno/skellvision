"""Offline benchmark registration; no network calls or paid execution."""
import hashlib,json
from pathlib import Path
from r5_pretrained import generation_spec
from r4_qualify import decode_intent

PROMPTS={
 'identity':'A weathered brass automaton walks past a window, turns, and remains recognizably the same character.',
 'occlusion':'A red toy truck passes behind a stone pillar and emerges on the other side, continuous camera.',
 'physics':'A ball rolls down a wooden ramp and bounces on a flat floor, stationary camera.',
 'camera':'Slow continuous dolly around a ceramic sculpture with consistent shadows and geometry.',
 'lighting':'A silver teapot on a table, soft window light changes gradually while camera stays still.',
 'motion':'A dancer performs a controlled full-body spin, feet visible, uninterrupted shot.',
}

def plan():
    return [{'case':case,'spec':generation_spec(prompt,seed,512,288,49,30,'model')} for case,prompt in PROMPTS.items() for seed in (314,271)]

def digest(path):
    p=Path(path)
    if p.is_symlink() or not p.is_file():raise ValueError('invalid asset')
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def blind_pair(case,seed,a,b,nonce):
    if case not in PROMPTS or seed not in (314,271) or not isinstance(nonce,bytes) or len(nonce)<16:raise ValueError('invalid case')
    x,y=digest(a),digest(b)
    if x==y:raise ValueError('identical videos')
    flip=hashlib.sha256(nonce+case.encode()+str(seed).encode()).digest()[0]&1
    private={'case':case,'seed':seed,'A':y if flip else x,'B':x if flip else y,'swapped':bool(flip)}
    public={'case':case,'seed':seed,'prompt':PROMPTS[case],'A':private['A'],'B':private['B']}
    return public,private

def score(rows):
    """No automated aesthetic scores: require each independent human rating, retain ties."""
    dims=('prompt','motion','consistency','artifacts','overall');seen=set();wins={'A':0,'B':0,'tie':0}
    if not isinstance(rows,list) or len(rows)>100000:raise ValueError('invalid rating set')
    for row in rows:
        if not isinstance(row,dict) or set(row)!={'case','seed','rater','ratings'} or row['case'] not in PROMPTS or row['seed'] not in (314,271) or not isinstance(row['rater'],str) or not row['rater'] or len(row['rater'])>128:raise ValueError('invalid rating')
        key=(row['case'],row['seed'],row['rater']);ratings=row['ratings']
        if key in seen or not isinstance(ratings,dict) or set(ratings)!=set(dims) or any(not isinstance(v,str) or v not in wins for v in ratings.values()):raise ValueError('duplicate or invalid rating')
        seen.add(key);wins[ratings['overall']]+=1
    return {'ratings':len(seen),'overall_preferences':wins,'complete':False,'note':'A/B labels may be randomized per pair; unblind using private mapping before model-level analysis. No quality promotion.'}

def unblind(rows,mappings):
    """Translate per-pair randomized labels to baseline/challenger after rating lock."""
    score(rows)
    cases={};counts={'baseline':0,'challenger':0,'tie':0}
    for m in mappings:
        if not isinstance(m,dict) or set(m)!={'case','seed','A','B','swapped'} or m['case'] not in PROMPTS or m['seed'] not in (314,271) or type(m['swapped']) is not bool or m['A']==m['B']:raise ValueError('invalid mapping')
        k=(m['case'],m['seed'])
        if k in cases:raise ValueError('duplicate mapping')
        cases[k]=m['swapped']
    for r in rows:
        k=(r['case'],r['seed']);v=r['ratings']['overall']
        if k not in cases:raise ValueError('missing mapping')
        counts['tie' if v=='tie' else 'challenger' if (v=='B') != cases[k] else 'baseline']+=1
    return {'preferences':counts,'pairs_rated':len({(r['case'],r['seed']) for r in rows}),'promotion_allowed':False}

def scene_intent(shot,description,references=None):
    """SkellMind scene data remains untrusted; no tools, shell, paid or network permissions."""
    return decode_intent(json.dumps({'schema':1,'shot':shot,'prompt':description,'references':references or {},'network_allowed':False,'paid_generation_allowed':False}).encode())

def run_campaign(model,manifest,output,*,approved=False):
    """Run 12 local jobs sequentially; stop on first error, never repeat a paid request.
    Must be executed in reviewed network-disabled environment with sufficient local GPU.
    """
    if approved is not True:raise PermissionError('explicit local GPU approval required')
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    from r5_pretrained import verify_model,generate
    verify_model(model,manifest);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    records=[]
    for job in plan():
        case=job['case'];spec=job['spec'];target=output/(case+'-'+str(spec['seed']))
        # Independent allocation measurements in the inherited adapter; no automatic quality promotion.
        record=generate(model,manifest,target,spec,approved=True);records.append({'case':case,**record})
        (output/'completed.json').write_text(json.dumps(records,indent=2)+'\n')
    return records

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--plan',action='store_true');p.add_argument('--model');p.add_argument('--manifest');p.add_argument('--output');p.add_argument('--approve-local-gpu',action='store_true');a=p.parse_args()
    if a.plan:print(json.dumps(plan(),indent=2))
    else:
        if not all((a.model,a.manifest,a.output)):p.error('provide model, manifest, output')
        print(json.dumps(run_campaign(a.model,json.loads(Path(a.manifest).read_text()),a.output,approved=a.approve_local_gpu),indent=2))
