"""Explicit local ComfyUI adapter. No workflow download, API nodes, or secret handling.
Trusted operator must review custom nodes and run ComfyUI in an offline sandbox.
"""
import copy, hashlib, json, re, urllib.request, urllib.error
from pathlib import Path

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        raise RuntimeError('redirect refused')

def prepare(graph, *, allowed_classes, prompt_node, seed_node, prompt, seed):
    if not isinstance(graph,dict) or not 1<=len(graph)<=512: raise ValueError('invalid API graph')
    if not isinstance(prompt,str) or not prompt.strip() or len(prompt)>4000 or '\x00' in prompt or type(seed) is not int or not 0<=seed<2**63: raise ValueError('invalid prompt or seed')
    if not isinstance(allowed_classes,(set,list,tuple)) or not allowed_classes: raise ValueError('explicit reviewed node allowlist required')
    if len(json.dumps(graph,allow_nan=False).encode())>2_000_000: raise ValueError('graph too large')
    g=copy.deepcopy(graph)
    for key,node in g.items():
        if not isinstance(key,str) or not key.isdecimal() or not isinstance(node,dict) or node.get('class_type') not in allowed_classes or not isinstance(node.get('inputs'),dict): raise ValueError('unapproved node')
    for key,field,value in [(prompt_node,'text',prompt),(seed_node,'seed',seed)]:
        if key not in g or field not in g[key]['inputs'] or type(g[key]['inputs'][field]) is not type(value): raise ValueError('invalid scalar binding')
        g[key]['inputs'][field]=value
    return g

def request(path, *, port=8188, data=None):
    if type(port) is not int or not 1024<=port<=65535 or not (path=='/prompt' or re.fullmatch(r'/history/[a-fA-F0-9-]{36}',path)): raise ValueError('invalid local request')
    req=urllib.request.Request('http://127.0.0.1:'+str(port)+path,data=None if data is None else json.dumps(data,allow_nan=False).encode(),headers={'Content-Type':'application/json'})
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    with opener.open(req,timeout=30) as resp:
        raw=resp.read(8_000_001)
    if len(raw)>8_000_000: raise ValueError('oversized response')
    result=json.loads(raw)
    if not isinstance(result,dict): raise ValueError('invalid response')
    return result

def submit(graph, *, approved=False, port=8188, **bindings):
    if approved is not True: raise PermissionError('explicit local generation approval required')
    g=prepare(graph,**bindings)
    response=request('/prompt',port=port,data={'prompt':g})
    pid=response.get('prompt_id','')
    if not isinstance(pid,str) or not re.fullmatch(r'[a-fA-F0-9-]{36}',pid): raise ValueError('invalid prompt id; inspect queue before retry')
    return {'prompt_id':pid,'workflow_sha256':hashlib.sha256(json.dumps(g,sort_keys=True).encode()).hexdigest()}

def history(pid, *, port=8188):
    return request('/history/'+pid,port=port)
