import json,time
from pathlib import Path
import torch
from safetensors.torch import save_file,load_file
from PIL import Image
from r4_latent import *

def run(out,updates=100,seed=530):
    out=Path(out); out.mkdir(parents=True,exist_ok=False); torch.set_num_threads(2)
    report={'seed':seed,'updates':updates,'device':'cpu','torch':torch.__version__,'validation_seed':seed+10000,'test_seed':seed+20000,'models':{}}
    for name,temporal in [('spatial',False),('temporal',True)]:
        torch.manual_seed(seed); model=ReferenceLatent(temporal); start=time.monotonic(); opt=torch.optim.Adam(model.parameters(),lr=.003)
        for i in range(updates):
            ref,motion,target=corpus(12,seed+i); pred=model(ref,motion)
            loss=(pred-target).abs().mean()+.1*(pred.diff(dim=1)-target.diff(dim=1)).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        report['models'][name]={'parameters':sum(p.numel() for p in model.parameters()),'seconds':time.monotonic()-start,'validation':evaluate(model,seed+10000)}
        save_file({k:v.detach().contiguous() for k,v in model.state_dict().items()},str(out/(name+'.safetensors')))
    winner=min(report['models'],key=lambda k:report['models'][k]['validation']['mae']); report['validation_winner']=winner
    model=ReferenceLatent(winner=='temporal'); model.load_state_dict(load_file(str(out/(winner+'.safetensors')))); model.eval()
    ref,motion,target=corpus(64,seed+20000); base=warp(ref,motion)
    report['analytic_test_mae']=float((base-target).abs().mean()); report['exact_teacher_test_mae']=float((base*(1-.025*torch.arange(5)[None,:,None,None])-target).abs().mean()); report['selected_test']=evaluate(model,seed+20000)
    with torch.no_grad(): pred=model(ref[:1],motion[:1])[0]
    frames=[Image.fromarray((f*255).byte().numpy()).resize((256,256),Image.Resampling.NEAREST) for f in pred]
    frames[0].save(out/'latent.gif',save_all=True,append_images=frames[1:],duration=200,loop=0)
    contact=Image.new('L',(640,384))
    for row,clip in enumerate([target[0],base[0],pred]):
        for col,f in enumerate(clip): contact.paste(Image.fromarray((f*255).byte().numpy()).resize((128,128),Image.Resampling.NEAREST),(col*128,row*128))
    contact.save(out/'contact.png'); (out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n'); return report
if __name__=='__main__': print(json.dumps(run('evidence/r4-latent'),indent=2))
