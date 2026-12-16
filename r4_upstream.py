"""Offline preflight for existing trusted upstream code; no automatic downloads."""
import json,re,subprocess,sys
from pathlib import Path
from director import qualify_manifest
from r4_qualify import hardware_plan
from skellvision import run as wan_run

def pinned_checkout(root,revision):
    root=Path(root).resolve()
    if not isinstance(revision,str) or not re.fullmatch('[a-f0-9]{40}',revision): raise ValueError('full Git commit required')
    def git(*args):
        return subprocess.run(['git','-C',str(root),*args],capture_output=True,text=True,check=True,timeout=10).stdout.strip()
    if git('rev-parse','HEAD')!=revision or git('status','--porcelain','--untracked-files=all'): raise ValueError('upstream checkout must match pinned clean commit')
    return root

def qualify_wan(job,upstream,revision,weights,manifest,output,allow_local=False):
    if not allow_local: raise PermissionError('explicit approval required')
    root=pinned_checkout(upstream,revision); weights=Path(weights).resolve()
    checked=qualify_manifest(weights,manifest)
    # Require the manifest to cover every regular file in the model directory.
    entries=list(weights.rglob('*'))
    if any(p.is_symlink() for p in entries): raise ValueError('symlink in weights tree')
    expected={str(p.relative_to(weights)) for p in entries if p.is_file()}
    if expected!={x['path'] for x in manifest}: raise ValueError('incomplete model manifest')
    if not hardware_plan()['device']=='cuda': raise RuntimeError('CUDA unavailable')
    result=wan_run(job,root,weights,output,allow_local=True)
    return dict(result,upstream_revision=revision,weights_verified=checked['verified_files'])

def ltx_lora_plan(root,revision,config):
    root=pinned_checkout(root,revision); trainer=root/'packages'/'ltx-trainer'; config=Path(config).resolve()
    if not (trainer/'scripts'/'train.py').is_file() or not config.is_file() or config.suffix not in ('.yaml','.yml'): raise ValueError('trusted LTX trainer and reviewed YAML required')
    return {'cwd':str(trainer),'argv':['uv','run','--offline','python','scripts/train.py',str(config)],'revision':revision,'executed':False,'note':'Preprocess dataset separately according to upstream docs; review YAML paths, rights, VRAM and budget before launch.'}
