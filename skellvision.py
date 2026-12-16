"""SkellVision R1: offline-first adapter to trusted, locally installed Wan2.2."""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

MODELS = {
    'wan5b': {'repo':'https://github.com/Wan-Video/Wan2.2','weights':'Wan-AI/Wan2.2-TI2V-5B','license':'Apache-2.0','state':'adapter','vram_gib':24},
    'wan-t2v': {'repo':'https://github.com/Wan-Video/Wan2.2','weights':'Wan-AI/Wan2.2-T2V-A14B','license':'Apache-2.0','state':'candidate'},
    'wan-i2v': {'repo':'https://github.com/Wan-Video/Wan2.2','weights':'Wan-AI/Wan2.2-I2V-A14B','license':'Apache-2.0','state':'candidate'},
    'ltx': {'repo':'https://github.com/Lightricks/LTX-2','weights':'Lightricks/LTX-2.5','license':'LTX-2.x Community; review','state':'candidate'},
    'kandinsky': {'repo':'https://github.com/kandinskylab/kandinsky-6','license':'MIT; verify weight/component terms','state':'candidate'},
    'helios': {'repo':'https://github.com/PKU-YuanGroup/Helios','license':'Apache-2.0; verify weight/component terms','state':'candidate'},
}

def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def hardware():
    try:
        r = subprocess.run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True)
        return [{'name': n.strip(),'vram_mib':int(m.strip())} for n,m in (line.rsplit(',',1) for line in r.stdout.splitlines() if line.strip())]
    except (OSError,ValueError,subprocess.SubprocessError):
        return []

def plan(prompt, seed, frames=121, size='1280*704', image=None):
    if not isinstance(prompt,str) or not prompt.strip() or len(prompt)>4000 or '\x00' in prompt: raise ValueError('invalid prompt')
    if type(seed) is not int or not 0<=seed<2**31: raise ValueError('invalid seed')
    if type(frames) is not int or frames not in range(17,122,4): raise ValueError('frames must be 4n+1, 17–121')
    if size not in ('1280*704','704*1280'): raise ValueError('unsupported resolution')
    return {'schema':1,'model':'wan5b','prompt':prompt,'seed':seed,'frames':frames,'size':size,'image':str(Path(image).resolve()) if image else None}

def command(job, upstream, weights, output):
    p=plan(job['prompt'],job['seed'],job['frames'],job['size'],job.get('image'))
    if job.get('schema')!=1 or job.get('model')!='wan5b': raise ValueError('unsupported job')
    script=Path(upstream).resolve()/'generate.py'
    cmd=[sys.executable,str(script),'--task','ti2v-5B','--size',p['size'],'--ckpt_dir',str(Path(weights).resolve()),'--offload_model','True','--convert_model_dtype','--t5_cpu','--prompt='+p['prompt'],'--base_seed',str(p['seed']),'--frame_num',str(p['frames']),'--save_file',str(Path(output).resolve())]
    if p['image']: cmd += ['--image',p['image']]
    return cmd

def probe(path):
    r=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=width,height,nb_read_frames,avg_frame_rate','-of','json',str(path)],capture_output=True,text=True,check=True,timeout=120)
    streams=json.loads(r.stdout)['streams']
    if len(streams)!=1: raise ValueError('missing video stream')
    s=streams[0]
    if min(int(s[k]) for k in ('width','height','nb_read_frames'))<=0: raise ValueError('invalid video')
    return s

def run(job, upstream, weights, output, *, allow_local=False, timeout=3600):
    if not allow_local: raise PermissionError('explicit local execution approval required')
    output=Path(output).resolve(); upstream=Path(upstream).resolve(); weights=Path(weights).resolve()
    if output.suffix.lower()!='.mp4' or output.exists(): raise ValueError('output must be new MP4')
    if not (upstream/'generate.py').is_file() or not weights.is_dir() or not any(weights.glob('*.safetensors')): raise ValueError('trusted upstream checkout and original local Wan weights required')
    if job.get('image') and not Path(job['image']).is_file(): raise ValueError('missing reference image')
    if not any(g['vram_mib']>=24500 for g in hardware()): raise RuntimeError('official 24 GiB GPU class required by R1; lower-VRAM backends unqualified')
    if not shutil.which('ffprobe'): raise RuntimeError('ffprobe unavailable')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.skellvision-',dir=output.parent) as tmp:
        stage=Path(tmp)/'result.mp4'; start=time.monotonic()
        cmd=command(job,upstream,weights,stage)
        env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1')
        subprocess.run(cmd,cwd=upstream,env=env,check=True,timeout=timeout)
        info=probe(stage)
        if int(info['nb_read_frames'])!=job['frames']: raise ValueError('unexpected frame count')
        # Exclusive destination: no overwrite even if another job races us.
        os.link(stage,output)
        return {'schema':1,'model':job['model'],'seed':job['seed'],'frames':info,'sha256':sha256(output),'elapsed_seconds':time.monotonic()-start,'prompt_sha256':hashlib.sha256(job['prompt'].encode()).hexdigest(),'backend_script_sha256':sha256(upstream/'generate.py')}

def audit_dataset(root, records):
    """Reject exact file duplication across splits and require explicit rights metadata.
    Does not establish legal rights or detect perceptual near duplicates."""
    root=Path(root).resolve(); seen={}; groups={}; counts={}
    if not isinstance(records,list) or not records or len(records)>100000: raise ValueError('invalid dataset')
    for item in records:
        if item.get('rights') not in ('owned','licensed','public-domain') or not str(item.get('provenance','')).strip(): raise ValueError('rights and provenance required')
        split=item.get('split'); group=item.get('group'); rel=Path(item['file']); path=(root/rel).resolve()
        if split not in ('train','validation','test') or not isinstance(group,str) or not group.strip() or rel.is_absolute() or not path.is_relative_to(root) or not path.is_file(): raise ValueError('invalid split, group or file')
        digest=sha256(path)
        if digest in seen or group in groups and groups[group]!=split: raise ValueError('duplicate file or group leakage')
        seen[digest]=split; groups[group]=split; counts[split]=counts.get(split,0)+1
    if set(counts)!= {'train','validation','test'}: raise ValueError('all three splits required')
    return counts

def main():
    p=argparse.ArgumentParser(); s=p.add_subparsers(dest='action',required=True)
    s.add_parser('models'); s.add_parser('hardware')
    for action in ('plan','generate'):
        a=s.add_parser(action); a.add_argument('--prompt',required=True); a.add_argument('--seed',type=int,default=42); a.add_argument('--frames',type=int,default=121); a.add_argument('--size',default='1280*704'); a.add_argument('--image')
        if action=='generate':
            a.add_argument('--upstream',required=True); a.add_argument('--weights',required=True); a.add_argument('--output',required=True); a.add_argument('--allow-local',action='store_true')
    a=s.add_parser('audit-dataset'); a.add_argument('root'); a.add_argument('manifest')
    a=p.parse_args()
    if a.action=='models': result=MODELS
    elif a.action=='hardware': result=hardware()
    elif a.action=='audit-dataset': result=audit_dataset(a.root,json.loads(Path(a.manifest).read_text(encoding='utf8')))
    else:
        result=plan(a.prompt,a.seed,a.frames,a.size,a.image)
        if a.action=='generate': result=run(result,a.upstream,a.weights,a.output,allow_local=a.allow_local)
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
