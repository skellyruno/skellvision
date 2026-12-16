"""Resumable, explicit opt-in local GPU campaign using R5's reviewed Wan runner.
One isolated subprocess per job. Never downloads or purchases. Failed jobs are
retained and never retried implicitly. Successful outputs are hash-rechecked.
"""
import argparse,hashlib,json,os,subprocess,sys,time,uuid
from pathlib import Path
from r5_pretrained import generation_spec
from r6_campaign import plan,digest


def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(x):return hashlib.sha256(canonical(x)).hexdigest()
def atomic(path,obj):
    p=Path(path);temp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
    with temp.open('xb') as f:f.write(canonical(obj)+b'\n');f.flush();os.fsync(f.fileno())
    os.replace(temp,p)

def read_json(path):
    p=Path(path)
    if p.is_symlink() or not p.is_file() or p.stat().st_size>8_000_000:raise ValueError('invalid evidence file')
    from r6_mind import unique
    return json.loads(p.read_bytes(),object_pairs_hook=unique,parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite JSON')))

def campaign_jobs(smoke=True):
    if type(smoke) is not bool:raise ValueError('invalid mode')
    if smoke:return [{'case':'smoke','spec':generation_spec('A red ceramic cup on a wooden table, slow camera movement.',707,256,256,5,8,'sequential')}]
    return plan()

def checked_output(directory,spec,manifest_id):
    p=Path(directory)
    if p.is_symlink() or not p.is_dir():raise ValueError('invalid job output')
    r=read_json(p/'run.json')
    if r.get('spec')!=spec or r.get('model_manifest_sha256')!=manifest_id or r.get('output_sha256')!=digest(p/'generated.mp4'):
        raise ValueError('output identity mismatch')
    # Decode every produced frame; no aesthetic claim. Require exact frame count.
    import cv2,math
    cap=cv2.VideoCapture(str(p/'generated.mp4'));n=0
    try:
        while n<=spec['num_frames']:
            ok,f=cap.read()
            if not ok:break
            if f.shape[:2]!=(spec['height'],spec['width']):raise ValueError('frame size mismatch')
            n+=1
        fps=cap.get(cv2.CAP_PROP_FPS)
    finally:cap.release()
    if n!=spec['num_frames'] or not math.isfinite(fps) or abs(fps-16)>0.1:raise ValueError('decoded output timing mismatch')
    return r

def launch(model,manifest,target,spec,timeout):
    cmd=[sys.executable,str(Path(__file__).with_name('r5_pretrained.py')),str(model),str(manifest),str(target),spec['prompt'],'--seed',str(spec['seed']),'--width',str(spec['width']),'--height',str(spec['height']),'--frames',str(spec['num_frames']),'--steps',str(spec['num_inference_steps']),'--offload',spec['offload'],'--approve-local-gpu']
    env=os.environ.copy();env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
    # Log directly to file instead of buffering unbounded child output.
    with target.with_suffix('.log').open('xb') as log:
        subprocess.run(cmd,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,timeout=timeout,check=True)


def run(model,manifest_path,output,*,approved=False,smoke=True,timeout=3600,worker=launch):
    if approved is not True:raise PermissionError('explicit local GPU approval required')
    if type(timeout) is not int or not 10<=timeout<=14400:raise ValueError('invalid timeout')
    manifest_path=Path(manifest_path).absolute();model=Path(model).absolute();manifest=read_json(manifest_path)
    from r5_pretrained import verify_model
    model=verify_model(model,manifest)
    # Preserve R5 exact manifest digest format for output compatibility.
    mid=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    jobs=campaign_jobs(smoke);identity={'schema':1,'manifest':mid,'jobs':jobs,'timeout_seconds':timeout}
    root=Path(output)
    if root.is_symlink():raise ValueError('invalid output path')
    root.mkdir(parents=True,exist_ok=True)
    lock=root/'.lock'
    # Crash leaves lock and in-progress directory for explicit human recovery.
    with lock.open('x') as f:f.write(str(os.getpid()))
    try:
        registration=root/'campaign.json'
        if registration.exists() or registration.is_symlink():
            if read_json(registration)!=identity:raise ValueError('campaign differs; use new directory')
        else:atomic(registration,identity)
        done=[]
        for job in jobs:
            spec=job['spec'];key=job['case']+'-'+str(spec['seed']);final=root/key;partial=root/(key+'.partial');failure=root/(key+'.failure.json')
            if final.exists() or final.is_symlink():
                done.append(checked_output(final,spec,mid));continue
            if any(p.exists() or p.is_symlink() for p in (partial,failure,partial.with_suffix('.log'))):raise RuntimeError('previous attempt retained; inspect and use a new campaign directory')
            started=time.time()
            try:
                worker(model,manifest_path,partial,spec,timeout)
                result=checked_output(partial,spec,mid)
                partial.rename(final);done.append(result)
            except Exception as e:
                atomic(failure,{'error_type':type(e).__name__,'started_unix':started,'elapsed_seconds':time.time()-started});raise
        return {'campaign_id':sha(identity),'completed':len(done),'records':done,'quality_qualified':False}
    finally:lock.unlink()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('manifest');p.add_argument('output');p.add_argument('--full',action='store_true');p.add_argument('--approve-local-gpu',action='store_true');p.add_argument('--timeout',type=int,default=3600);a=p.parse_args()
    # Fail before model scanning or creating output on unavailable hardware.
    if not a.approve_local_gpu:p.error('explicit local GPU approval required')
    import torch
    if not torch.cuda.is_available():p.error('CUDA unavailable; no execution')
    print(json.dumps(run(a.model,a.manifest,a.output,approved=True,smoke=not a.full,timeout=a.timeout),indent=2))
