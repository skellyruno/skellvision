"""Controlled paired restoration, not a foundation-model competition.
Validation photos are transformed; encoded rendered clips are holdout only.
Original third-party assets are not copied into the output directory.
"""
import argparse,json,time
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw
from skimage import data
from r5_video import decode_video,spatial,temporal_features,paired_metrics,file_digest


def photo_clip(image):
    if image.ndim==2: image=np.repeat(image[...,None],3,-1)
    a=cv2.resize(image,(192,128),interpolation=cv2.INTER_AREA)
    return np.stack([cv2.warpAffine(a,np.float32([[1,0,i*.65],[0,1,i*.3]]),(192,128),borderMode=cv2.BORDER_REFLECT) for i in range(16)])


def corrupt(clean,seed):
    rng=np.random.default_rng(seed); noise=rng.normal(0,7,clean.shape).astype(np.float32)
    return np.clip(np.rint(clean.astype(np.float32)+noise),0,255).astype(np.uint8)


def features(noisy):
    a=noisy.astype(np.float32); t,s,audit=temporal_features(noisy)
    return a,t-a,(spatial(noisy).astype(np.float32)-a)*(s>0)[...,None],audit


def candidate(feat,params):
    a,t,s,_=feat; return np.clip(np.rint(a+params[0]*t+params[1]*s),0,255).astype(np.uint8)


def run(root,out):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(1)
    # Fit bounded residual weights to two training photographs, choose candidate using two distinct validation photographs.
    gram=np.eye(2)*1e-6; rhs=np.zeros(2)
    for i,name in enumerate(('astronaut','coffee')):
        clean=photo_clip(getattr(data,name)()); noisy=corrupt(clean,100+i); a,t,s,_=features(noisy)
        x=np.stack([t.ravel(),s.ravel()],axis=1).astype(np.float64); y=(clean.astype(np.float32)-a).ravel();gram+=x.T@x;rhs+=x.T@y
    learned=np.clip(np.linalg.solve(gram,rhs),0,1).tolist()
    options={'learned':learned,'temporal_only':[1.,0.],'conservative':[.6,.2],'identity':[0.,0.]}
    validation={k:[] for k in options}
    for i,name in enumerate(('chelsea','camera')):
        clean=photo_clip(getattr(data,name)());feat=features(corrupt(clean,200+i))
        for k,v in options.items(): validation[k].append(paired_metrics(clean,candidate(feat,v))['mse'])
    winner=min(validation,key=lambda k:float(np.mean(validation[k])))
    results={'opencv':cv2.__version__,'numpy':np.__version__,'training_sources':['skimage astronaut','skimage coffee'],'validation_sources':['skimage chelsea','skimage camera'],'noise_sigma_8bit':7,'options':options,'validation_mse':validation,'winner':winner,'test':{},'note':'rendered encoded videos, independent of photos, not camera footage; injected noise, original decoded frames as teacher; b.mp4 and world.mp4 belong to same content family; no foundation model generation or cinematic quality claim'}
    sheet=Image.new('RGB',(720,2*162),'white'); draw=ImageDraw.Draw(sheet)
    for row,name in enumerate(('a.mp4','world.mp4')):
        path=root/name;clean,fps=decode_video(path,limit=24,stride=3,edge=320,start=40);noisy=corrupt(clean,300+row)
        start=time.perf_counter();feat=features(noisy); elapsed=time.perf_counter()-start
        output=candidate(feat,options[winner]);blur=spatial(noisy)
        results['test'][name]={'sha256':file_digest(path),'frames':len(clean),'shape':list(clean.shape),'fps':fps,'identity':paired_metrics(clean,noisy),'spatial':paired_metrics(clean,blur),'selected':paired_metrics(clean,output),'audit':feat[-1],'cpu_seconds_features':elapsed}
        for col,(label,frames) in enumerate((('Original',clean),('Corrupted',noisy),('Spatial',blur),('Selected',output))):
            img=Image.fromarray(frames[len(frames)//2]);img.thumbnail((176,136));sheet.paste(img,(180*col,162*row+21));draw.text((180*col+4,162*row+3),f'{name}: {label}',fill='black')
    (out/'metrics.json').write_text(json.dumps(results,indent=2)+'\n');sheet.save(out/'contact.png');return results

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('fixture_dir');p.add_argument('output');a=p.parse_args();print(json.dumps(run(a.fixture_dir,a.output),indent=2))
