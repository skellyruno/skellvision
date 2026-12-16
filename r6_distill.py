"""Distil the frozen R5 appearance encoder; not video-model or identity distillation."""
import hashlib, json, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from r5_appearance import Appearance, patches, baseline, retrieval

class Student(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(192,width),nn.ReLU(),nn.Linear(width,32))
    def forward(self,x):
        return F.normalize(self.net(F.avg_pool2d(x,4).flatten(1)),dim=-1)

def quantize(net):
    if torch.backends.quantized.engine not in ('x86','fbgemm','qnnpack','onednn'):
        raise RuntimeError('no supported dynamic int8 engine')
    return torch.ao.quantization.quantize_dynamic(net.eval(),{nn.Linear},dtype=torch.qint8,inplace=False)

def size(net):
    # Parameter payload only; excludes metadata and packed-kernel overhead.
    if isinstance(net.net[0],nn.Linear): return sum(p.numel()*p.element_size() for p in net.parameters())
    return sum(m.weight().numel()+m.bias().numel()*m.bias().element_size() for m in net.net if hasattr(m,'weight') and callable(m.weight))

def timed(net,x):
    with torch.inference_mode():
        for _ in range(10): net(x)
        samples=[]
        for _ in range(5):
            start=time.perf_counter()
            for _ in range(100): net(x)
            samples.append((time.perf_counter()-start)/100)
    return sorted(samples)[2]

def run(teacher_path,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False); torch.set_num_threads(1);torch.manual_seed(606)
    teacher=Appearance();teacher.load_state_dict(load_file(str(teacher_path)));teacher.eval().requires_grad_(False)
    train=['coffee','chelsea','rocket','immunohistochemistry']; val=['camera','brick']; test=['grass','gravel','colorwheel','moon']
    # Same source partitions as R5; new seeds and more patches. Not a fresh independent corpus.
    a,b=patches(train,611,96);v,w=patches(val,622,48);x,y=patches(test,633,48)
    trainx=torch.cat((a,b)); valx=torch.cat((v,w)); testx=torch.cat((x,y))
    with torch.no_grad(): targets=teacher(trainx);vt=teacher(valx);tt=teacher(testx)
    results=[]; states={}
    for width in (16,32,64):
        torch.manual_seed(606);g=torch.Generator().manual_seed(606);net=Student(width);opt=torch.optim.Adam(net.parameters(),lr=.002);best=float('inf');state=None
        for step in range(160):
            idx=torch.randint(len(trainx),(64,),generator=g);loss=(net(trainx[idx])-targets[idx]).square().mean();opt.zero_grad();loss.backward();opt.step()
            if (step+1)%20==0:
                with torch.no_grad(): score=float((net(valx)-vt).square().mean())
                if score<best: best=score;state={k:t.detach().clone() for k,t in net.state_dict().items()}
        states[width]=state;results.append({'width':width,'parameters':sum(p.numel() for p in net.parameters()),'validation_mse':best})
    selected=min(results,key=lambda d:d['validation_mse'])['width'];net=Student(selected);net.load_state_dict(states[selected]);net.eval();save_file(states[selected],str(out/'student.safetensors'))
    q=quantize(net)
    with torch.inference_mode():
        output={'teacher_sha256':hashlib.sha256(Path(teacher_path).read_bytes()).hexdigest(),'train_sources':train,'validation_sources':val,'test_sources':test,'candidates':results,'selected_width':selected,'seed':606,'test_queries':len(x),'teacher':retrieval(teacher(x),teacher(y)),'student':retrieval(net(x),net(y)),'int8':retrieval(q(x),q(y)),'baseline':retrieval(baseline(x),baseline(y)),'student_teacher_mse':float((net(testx)-tt).square().mean()),'quantization_mse':float((q(testx)-net(testx)).square().mean()),'fp32_payload_bytes':size(net),'int8_payload_bytes_excluding_metadata':size(q),'engine':torch.backends.quantized.engine,'fp32_seconds_per_batch32':timed(net,x[:32]),'int8_seconds_per_batch32':timed(q,x[:32]),'teacher_seconds_per_batch32':timed(teacher,x[:32]),'note':'Frozen R5 local teacher, not cross-upstream-model distillation; test sources reused from R5 with new patch seeds. CPU dynamic int8, not GPU VRAM qualification.'}
    (out/'metrics.json').write_text(json.dumps(output,indent=2)+'\n');return output

if __name__=='__main__':
    import sys
    print(json.dumps(run(sys.argv[1],sys.argv[2]),indent=2))
