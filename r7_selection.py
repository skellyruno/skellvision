"""Evidence-only selection and bounded regeneration plans; no automatic execution."""
import math


def select(candidates,*,max_seconds,max_bytes):
    if type(max_seconds) not in (float,int) or not math.isfinite(max_seconds) or max_seconds<=0 or type(max_bytes) is not int or max_bytes<=0:raise ValueError('invalid budget')
    if not isinstance(candidates,list) or len(candidates)>64:raise ValueError('invalid candidates')
    seen=set();accepted=[]
    for r in candidates:
        if not isinstance(r,dict) or set(r)!={'id','seconds','peak_bytes','quality','reviewed','output_hash'}:raise ValueError('invalid record')
        i=r['id'];s=r['seconds'];b=r['peak_bytes'];q=r['quality'];h=r['output_hash']
        if not isinstance(i,str) or not 1<=len(i)<=128 or i in seen or type(s) not in (int,float) or not math.isfinite(s) or s<=0 or type(b) is not int or b<=0 or type(q) not in (float,int) or not math.isfinite(q) or not 0<=q<=1 or type(r['reviewed']) is not bool or not isinstance(h,str) or len(h)!=64 or any(c not in '0123456789abcdef' for c in h):raise ValueError('invalid evidence')
        seen.add(i)
        if r['reviewed'] and s<=max_seconds and b<=max_bytes:accepted.append(r)
    # Caller supplies human-reviewed score. Never use low motion as quality proxy.
    winner=min(accepted,key=lambda r:(-r['quality'],r['seconds'],r['peak_bytes'],r['id'])) if accepted else None
    return {'winner':dict(winner) if winner else None,'eligible':len(accepted),'automatic_execution':False,'note':'quality supplied by reviewer; not a model quality certification'}


def next_seed(used,*,limit=3):
    if type(limit) is not int or not 1<=limit<=16 or not isinstance(used,list) or len(used)>limit or any(type(x) is not int or not 0<=x<2**63 for x in used) or len(set(used))!=len(used):raise ValueError('invalid attempt budget')
    if len(used)==limit:return None
    for n in range(limit+1):
        if n not in used:return {'seed':n,'requires_review':True,'automatic_execution':False}
    raise AssertionError('unreachable')
