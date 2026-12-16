"""R6 held-out layered-occlusion and encoded-video audit; not cinematic synthesis."""
import json,sys
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw
from skimage import data
from r5_video import decode_video,spatial,refine,paired_metrics,file_digest
from r6_occlusion import fixture,compare,blend
from r5_experiment import corrupt

def run(root,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(1)
    # Fixed gates before this evaluation; no tuning using test results.
    metrics={'layered':{},'encoded':{},'note':'Known occlusions on public photo textures, plus rendered fixtures; no real camera or generated-video quality claim. R5 a/world reused, b belongs to same local corpus.'}
    sheet=Image.new('RGB',(640,4*138),'white');draw=ImageDraw.Draw(sheet)
    for i,(a,b) in enumerate((('grass','coffee'),('brick','rocket'),('gravel','chelsea'),('moon','astronaut'))):
        clean,noisy,edges=fixture(getattr(data,a)(),getattr(data,b)(),740+i)
        scores,audit,result=compare(clean,noisy,edges);metrics['layered'][a+'-'+b]={'metrics':scores,'audit':audit,'boundary_pixels':int(edges.sum())}
        for j,(label,clip) in enumerate((('Clean',clean),('Noisy',noisy),('R5',refine(noisy)[0]),('R6',result))):
            draw.text((160*j+3,138*i+3),a+' '+label,fill='black');sheet.paste(Image.fromarray(clip[6]),(160*j,138*i+20))
    for i,name in enumerate(('a.mp4','b.mp4','world.mp4')):
        path=Path(root)/name;clean,fps=decode_video(path,limit=24,stride=3,edge=320,start=40);noisy=corrupt(clean,840+i);out6,audit=blend(noisy);old,_=refine(noisy)
        metrics['encoded'][name]={'sha256':file_digest(path),'frames':len(clean),'fps':fps,'audit':audit,'scores':{k:paired_metrics(clean,v) for k,v in [('identity',noisy),('spatial',spatial(noisy)),('r5',old),('r6',out6)]}}
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n');sheet.save(out/'contact.png');return metrics
if __name__=='__main__':print(json.dumps(run(sys.argv[1],sys.argv[2]),indent=2))
