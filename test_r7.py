import hashlib,json,tempfile,unittest
from pathlib import Path
import cv2,numpy as np
from r7_memory import ReferenceMemory,descriptor,choose
from r7_selection import select,next_seed
from r7_gpu import run,campaign_jobs,checked_output,read_json

class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(7);self.ref=self.rng.integers(0,256,(1,32,32,3),dtype=np.uint8)
        self.distractors=self.rng.integers(0,256,(6,32,32,3),dtype=np.uint8)
    def test_reappearance(self):
        m=ReferenceMemory(self.ref);self.assertEqual(m.match(self.distractors)['state'],'unobserved');self.assertEqual(m.match(np.concatenate((self.distractors,self.ref)))['index'],6)
    def test_ambiguous(self):
        m=ReferenceMemory(self.ref);self.assertIsNone(m.match(np.concatenate((self.ref,self.ref)))['index'])
    def test_immutable(self):
        m=ReferenceMemory(self.ref);old=self.ref.copy();self.ref[:]=0;self.assertEqual(m.match(old)['index'],0)
    def test_flat_reference(self):
        with self.assertRaises(ValueError):ReferenceMemory(np.zeros_like(self.ref))
    def test_invalid(self):
        with self.assertRaises(ValueError):choose([float('nan')])
        with self.assertRaises(ValueError):descriptor(self.ref.astype(float))
    def test_duplicate_tie_even_zero_margin(self):self.assertIsNone(choose([.8,.8],margin=0)['index'])

class SelectionTests(unittest.TestCase):
    def row(self,i,quality,reviewed=True,seconds=1,peak=2):return dict(id=i,seconds=seconds,peak_bytes=peak,quality=quality,reviewed=reviewed,output_hash='a'*64)
    def test_budget_and_review(self):
        r=select([self.row('a',.7),self.row('b',.9,False),self.row('c',.8,seconds=4)],max_seconds=2,max_bytes=4);self.assertEqual(r['winner']['id'],'a');self.assertFalse(r['automatic_execution'])
    def test_no_evidence(self):self.assertIsNone(select([],max_seconds=1,max_bytes=1)['winner'])
    def test_seed_limit(self):self.assertEqual(next_seed([0,2])['seed'],1);self.assertIsNone(next_seed([0,1,2]))
    def test_invalid_evidence(self):
        with self.assertRaises(ValueError):select([self.row('a',float('nan'))],max_seconds=1,max_bytes=1)
        with self.assertRaises(ValueError):select([self.row('a',.5),self.row('a',.6)],max_seconds=1,max_bytes=1)

class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name);self.model=self.root/'model';self.model.mkdir();(self.model/'model_index.json').write_text('{"_class_name":"WanPipeline"}');(self.model/'model.safetensors').write_bytes(b'synthetic test fixture, not weights');self.m={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in self.model.iterdir()};self.manifest=self.root/'manifest.json';self.manifest.write_text(json.dumps(self.m));self.out=self.root/'out';self.calls=0
    def worker(self,model,manifest,target,spec,timeout):
        self.calls+=1;target.mkdir();path=target/'generated.mp4';writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),16,(spec['width'],spec['height']))
        if not writer.isOpened():raise RuntimeError('MP4 encoder unavailable')
        try:
            for i in range(spec['num_frames']):writer.write(np.full((spec['height'],spec['width'],3),i*10,dtype=np.uint8))
        finally:writer.release()
        r={'spec':spec,'model_manifest_sha256':hashlib.sha256(json.dumps(self.m,sort_keys=True).encode()).hexdigest(),'output_sha256':hashlib.sha256(path.read_bytes()).hexdigest()};(target/'run.json').write_text(json.dumps(r))
    def invoke(self,**kw):return run(self.model,self.manifest,self.out,approved=True,worker=self.worker,**kw)
    def test_resume(self):
        self.assertEqual(self.invoke()['completed'],1);self.assertEqual(self.invoke()['completed'],1);self.assertEqual(self.calls,1)
    def test_tamper(self):
        self.invoke();p=next(self.out.glob('smoke-*'))/'generated.mp4';p.write_bytes(b'bad');
        with self.assertRaises(ValueError):self.invoke()
    def test_mismatch(self):
        self.invoke();
        with self.assertRaises(ValueError):self.invoke(timeout=60)
    def test_failure_not_retried(self):
        calls=[]
        def bad(*a):calls.append(1);raise RuntimeError('simulated worker crash')
        for _ in range(2):
            with self.assertRaises(RuntimeError):run(self.model,self.manifest,self.out,approved=True,worker=bad)
        self.assertEqual(len(calls),1);self.assertEqual(len(list(self.out.glob('*.failure.json'))),1)
    def test_no_approval(self):
        with self.assertRaises(PermissionError):run(self.model,self.manifest,self.out,worker=self.worker)
        self.assertFalse(self.out.exists())
    def test_plan(self):self.assertEqual(len(campaign_jobs()),1);self.assertEqual(len(campaign_jobs(False)),12)
    def test_lock(self):
        self.out.mkdir();(self.out/'.lock').touch()
        with self.assertRaises(FileExistsError):self.invoke()
    def test_json_duplicate(self):
        p=self.root/'duplicate';p.write_text('{"x":1,"x":2}')
        with self.assertRaises(ValueError):read_json(p)


class TransferTests(unittest.TestCase):
    def setUp(self):
        from safetensors.numpy import save_file
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name);self.rows=[];rng=np.random.default_rng(76);w=rng.normal(size=(4,7)).astype(np.float32)
        for i,k in enumerate(('train','validation','test')):
            x=rng.normal(size=(32,4)).astype(np.float32);p=self.root/f'{k}.safetensors';save_file({'student':x,'teacher':x@w},str(p));self.rows.append({'split':k,'source_id':f'fixture-{i}','path':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'teacher_id':'fixture-teacher','student_id':'fixture-student','alignment_reviewed':True})
    def test_projection(self):
        from r7_latent_transfer import fit
        r,w=fit(self.rows,self.root);self.assertLess(r['scores']['test']['projected_mse'],1e-5);self.assertFalse(r['promotion_allowed']);self.assertEqual(w['weight'].shape,(4,7))
    def test_leakage(self):
        from r7_latent_transfer import fit
        self.rows[2]['source_id']=self.rows[0]['source_id']
        with self.assertRaises(ValueError):fit(self.rows,self.root)
    def test_mismatch(self):
        from r7_latent_transfer import fit
        self.rows[1]['sha256']='a'*64
        with self.assertRaises(ValueError):fit(self.rows,self.root)
    def test_unreviewed(self):
        from r7_latent_transfer import fit
        self.rows[1]['alignment_reviewed']=False
        with self.assertRaises(ValueError):fit(self.rows,self.root)

class FootageTests(unittest.TestCase):
    def test_unreviewed_rejected(self):
        from r7_footage import audit
        width=json.loads(Path('evidence/r6-adaptive/metrics.json').read_text())['winner']
        with self.assertRaises(ValueError):audit('.', [{'source_id':'unreviewed','path':'x.mp4','sha256':'a'*64,'rights_reviewed':False,'camera_capture':True,'start':0}], 'evidence/r6-adaptive/gate.safetensors',width)

    def test_encoded_fixture_audit(self):
        # Synthetic fixture validates intake/metrics only, not camera provenance.
        from r7_footage import audit
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'test.mp4'; writer=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*'mp4v'),16,(64,64))
            if not writer.isOpened():raise RuntimeError('MP4 encoder unavailable')
            try:
                for i in range(24):
                    f=np.zeros((64,64,3),np.uint8);f[20:36,10+i:26+i]=180;writer.write(f)
            finally:writer.release()
            row={'source_id':'synthetic-unit-test','path':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'rights_reviewed':True,'camera_capture':True,'start':0}
            width=json.loads(Path('evidence/r6-adaptive/metrics.json').read_text())['winner']
            result=audit(tmp,[row],'evidence/r6-adaptive/gate.safetensors',width)
            self.assertEqual(result['records'][0]['frames'],12);self.assertEqual(set(result['records'][0]['scores']),{'input','spatial','r5','r6'})
            with self.assertRaises(ValueError):audit(tmp,[row,row],'evidence/r6-adaptive/gate.safetensors',width)

if __name__=='__main__':unittest.main()
