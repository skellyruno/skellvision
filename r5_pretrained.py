"""Opt-in offline Wan 2.1 Diffusers execution. No automatic downloads.
Requires a reviewed local checkpoint and installed trusted dependencies.
GPU path is deliberately unqualified until a real run produces evidence.
"""
import argparse, hashlib, json, os, time
from pathlib import Path


def verify_model(root, manifest):
    root=Path(root)
    if root.is_symlink() or not root.is_dir(): raise ValueError('local model directory required')
    root=root.resolve(); files={}
    if not isinstance(manifest,dict) or not 1<=len(manifest)<=10000: raise ValueError('invalid model manifest')
    for path in root.rglob('*'):
        if path.is_symlink(): raise ValueError('symlink in model directory')
        if path.is_file():
            if path.suffix.lower() in {'.py','.pkl','.pickle','.pt','.pth','.bin','.ckpt','.dll','.so','.exe'}: raise ValueError('unsafe or non-safetensors model file')
            files[path.relative_to(root).as_posix()]=path
    if set(files)!=set(manifest) or 'model_index.json' not in files or not any(p.endswith('.safetensors') for p in files): raise ValueError('incomplete safetensors model manifest')
    for name,path in files.items():
        expected=manifest[name]
        if not isinstance(expected,str) or len(expected)!=64 or any(c not in '0123456789abcdef' for c in expected): raise ValueError('invalid sha256')
        with path.open('rb') as f: actual=hashlib.file_digest(f,'sha256').hexdigest()
        if actual!=expected: raise ValueError('model checksum mismatch')
    if files['model_index.json'].stat().st_size>1_000_000: raise ValueError('oversized model index')
    index=json.loads(files['model_index.json'].read_text());
    if index.get('_class_name')!='WanPipeline': raise ValueError('only reviewed WanPipeline layout supported')
    return root


def generation_spec(prompt,seed,width,height,frames,steps,offload):
    if not isinstance(prompt,str) or not 1<=len(prompt.strip())<=4096 or type(seed) is not int or not 0<=seed<2**63: raise ValueError('invalid prompt or seed')
    if any(type(n) is not int for n in (width,height,frames,steps)) or not (256<=width<=832 and 256<=height<=832 and width%16==height%16==0 and 5<=frames<=81 and (frames-1)%4==0 and 1<=steps<=60): raise ValueError('invalid generation budget')
    if offload not in ('model','sequential','none'): raise ValueError('invalid offload policy')
    return {'prompt':prompt,'seed':seed,'width':width,'height':height,'num_frames':frames,'num_inference_steps':steps,'offload':offload}


def generate(root,manifest,output,spec,*,approved=False):
    if approved is not True: raise PermissionError('explicit local GPU approval required')
    spec=generation_spec(spec['prompt'],spec['seed'],spec['width'],spec['height'],spec['num_frames'],spec['num_inference_steps'],spec['offload'])
    root=verify_model(root,manifest); output=Path(output)
    if output.exists(): raise FileExistsError(output)
    # Enforce offline loading in a fresh worker process; reviewed dependencies and weights only.
    os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'; os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; no pretrained execution')
    from diffusers import WanPipeline, AutoencoderKLWan
    from diffusers.utils import export_to_video
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
    vae=AutoencoderKLWan.from_pretrained(str(root),subfolder='vae',torch_dtype=torch.float32,local_files_only=True,use_safetensors=True)
    pipe=WanPipeline.from_pretrained(str(root),vae=vae,torch_dtype=dtype,local_files_only=True,use_safetensors=True)
    if spec['offload']=='model': pipe.enable_model_cpu_offload()
    elif spec['offload']=='sequential': pipe.enable_sequential_cpu_offload()
    else: pipe.to('cuda')
    torch.cuda.synchronize(); load_seconds=time.perf_counter()-start; start=time.perf_counter()
    with torch.inference_mode():
        frames=pipe(prompt=spec['prompt'],width=spec['width'],height=spec['height'],num_frames=spec['num_frames'],num_inference_steps=spec['num_inference_steps'],generator=torch.Generator(device='cpu').manual_seed(spec['seed'])).frames[0]
    torch.cuda.synchronize(); inference_seconds=time.perf_counter()-start
    if len(frames)!=spec['num_frames']: raise RuntimeError('unexpected generated frame count')
    output.mkdir(parents=True,exist_ok=False)
    target=output/'generated.mp4'; export_to_video(frames,str(target),fps=16)
    with target.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    result={'model_manifest_sha256':hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest(),'spec':spec,'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),'load_wall_seconds':load_seconds,'inference_wall_seconds':inference_seconds,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'output_sha256':digest,'quality_qualified':False}
    (output/'run.json').write_text(json.dumps(result,indent=2)+'\n');return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('manifest');p.add_argument('output');p.add_argument('prompt');p.add_argument('--seed',type=int,default=42);p.add_argument('--width',type=int,default=512);p.add_argument('--height',type=int,default=288);p.add_argument('--frames',type=int,default=17);p.add_argument('--steps',type=int,default=30);p.add_argument('--offload',choices=['model','sequential','none'],default='model');p.add_argument('--approve-local-gpu',action='store_true');a=p.parse_args();print(json.dumps(generate(a.model,json.loads(Path(a.manifest).read_text()),a.output,generation_spec(a.prompt,a.seed,a.width,a.height,a.frames,a.steps,a.offload),approved=a.approve_local_gpu),indent=2))
