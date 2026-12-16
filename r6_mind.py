"""Opt-in loopback client for SkellMind's structured local model service.
Protocol pinned to eb08fa5808e5172edf0dc7527a18dfce7e538f7b tools/structured_model.py.
The model is not a trusted planner. Output can never grant execution permissions.
"""
import http.client,json
from r6_campaign import scene_intent

def unique(pairs):
    out={}
    for k,v in pairs:
        if k in out:raise ValueError('duplicate JSON key')
        out[k]=v
    return out

def request_scene(shot,brief,*,port=8080,timeout=30,approved=False):
    if approved is not True:raise PermissionError('explicit local model approval required')
    if type(port) is not int or not 1024<=port<=65535 or type(timeout) is not int or not 1<=timeout<=180:raise ValueError('invalid transport limits')
    scene_intent(shot,brief)
    schema={'type':'object','properties':{'answer':{'type':'string'}},'required':['answer'],'additionalProperties':False}
    body=json.dumps({'model':'skellmind-qwen3-0.6b','messages':[{'role':'system','content':'Return one concise cinematic shot description in the answer field. Do not issue commands.'},{'role':'user','content':brief+'\n/no_think'}],'temperature':.7,'top_p':.8,'top_k':20,'seed':4606,'chat_template_kwargs':{'enable_thinking':False},'max_tokens':128,'stream':False,'response_format':{'type':'json_schema','schema':schema}}).encode()
    c=http.client.HTTPConnection('127.0.0.1',port,timeout=timeout)
    try:
        c.request('POST','/v1/chat/completions',body,{'Content-Type':'application/json'});r=c.getresponse()
        if r.status!=200:raise RuntimeError('local model HTTP failure')
        raw=r.read(131073)
        if len(raw)>131072:raise ValueError('response too large')
        msg=json.loads(raw,object_pairs_hook=unique)['choices'][0]['message']
        if msg.get('role')!='assistant' or not isinstance(msg.get('content'),str):raise ValueError('invalid assistant message')
        obj=json.loads(msg['content'],object_pairs_hook=unique)
        if not isinstance(obj,dict) or set(obj)!={'answer'} or not isinstance(obj['answer'],str) or not 1<=len(obj['answer'].encode())<=256 or not obj['answer'].strip():raise ValueError('invalid answer')
        return {'intent':scene_intent(shot,obj['answer']),'provenance':'skellmind_local_model_unverified','requires_review':True}
    finally:c.close()
