"""Actual captured stereo correspondence: local public skimage fixture.
Stereo disparity is not temporal motion. No character identity claim.
"""
import argparse,json,time
from pathlib import Path
import numpy as np,cv2,torch
from skimage import data
from safetensors.torch import load_file
from r5_appearance import Appearance
from r7_memory import descriptor,neural_descriptor,choose


def run(output,teacher):
    out=Path(output);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);cv2.setNumThreads(1)
    left,right,disp=data.stereo_motorcycle();net=Appearance();net.load_state_dict(load_file(str(teacher)));net.eval()
    rng=np.random.default_rng(707); eligible=np.argwhere(np.isfinite(disp)&(disp>3)&(disp<100)); rng.shuffle(eligible)
    rows=[];radius=16; start=time.perf_counter()
    for y,x in eligible:
        y,x=int(y),int(x); d=float(disp[y,x]);target=x-d
        if y<radius or y+radius>=left.shape[0] or x<radius+104 or x+radius>=left.shape[1]:continue
        ref=left[y-radius:y+radius,x-radius:x+radius][None]; region=disp[y-4:y+5,x-4:x+5]
        if not np.isfinite(region).all() or np.max(abs(region-d))>1.5 or ref.std()<12:continue
        xs=np.arange(x-100,x+1,2); patches=np.stack([right[y-radius:y+radius,j-radius:j+radius] for j in xs]);
        s0=(descriptor(patches)@descriptor(ref).T).ravel();s1=(neural_descriptor(patches,net)@neural_descriptor(ref,net).T).ravel()
        # Neighboring positions represent the same candidate; compare peak against distinct alternatives.
        scores={'conventional':s0,'learned':s1,'equal_fusion':(s0+s1)/2};record={'x':x,'y':y,'disparity':d,'methods':{}}
        for name,s in scores.items():
            idx=int(s.argmax()); distinct=np.flatnonzero(np.abs(xs-xs[idx])>=8); candidates=np.r_[idx,distinct]; selected=choose(s[candidates],threshold=.7,margin=.03)
            record['methods'][name]={'error_px':float(abs(xs[idx]-target)),'accepted':selected['index'] is not None}
        rows.append(record)
        if len(rows)==128:break
    if len(rows)!=128:raise RuntimeError('insufficient stereo fixtures')
    metrics={}
    for name in rows[0]['methods']:
        a=[r['methods'][name] for r in rows];kept=[v for v in a if v['accepted']];metrics[name]={'queries':len(a),'within_3px':sum(v['error_px']<=3 for v in a),'median_error_px':float(np.median([v['error_px'] for v in a])),'accepted':len(kept),'accepted_within_3px':sum(v['error_px']<=3 for v in kept)}
    result={'dataset':'skimage.data.stereo_motorcycle (captured rectified stereo pair)','seed':707,'query_count':len(rows),'candidate_spacing_px':2,'metrics':metrics,'elapsed_seconds':time.perf_counter()-start,'rows':rows,'limitations':'Single scene; locally planar textured patches selected using known disparity. No temporal, occlusion, semantic or character identity qualification. Fixed thresholds not calibrated for deployment.'}
    (out/'metrics.json').write_text(json.dumps(result,indent=2)+'\n');return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output');p.add_argument('teacher');a=p.parse_args(); print(json.dumps(run(a.output,a.teacher)['metrics'],indent=2))
