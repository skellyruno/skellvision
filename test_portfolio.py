import unittest, hashlib, copy
from unittest.mock import patch
import portfolio as p, workflow as w

def row(model,case='1',split='test',score=.5,seconds=10):
    return dict(model=model,case=case,group=case,split=split,protocol='blind-v1',hardware='gpu1',task='text',output_sha256=hashlib.sha256((model+case+split).encode()).hexdigest(),score=score,gpu_seconds=seconds,seed=42,spec='720p-5s')
class Portfolio(unittest.TestCase):
    def test_eligible(self): self.assertEqual(p.eligible('text',{'wan5b':True,'ltx25':False,'h3':True}),['h3','wan5b'])
    def test_task(self): self.assertEqual(p.eligible('audio_video',{'wan5b':True,'ltx25':True,'kandinsky-lite':True}),['kandinsky-lite','ltx25'])
    def test_unknown(self):
        with self.assertRaises(ValueError): p.eligible('unknown',{})
    def test_compare(self):
        a=p.compare([row('a'),row('b',score=.75)],budget=20,baseline='a',challenger='b'); self.assertEqual(a['wins'],1); self.assertAlmostEqual(a['mean_delta'],.25)
    def test_missing(self):
        with self.assertRaises(ValueError): p.compare([row('a')],budget=20,baseline='a',challenger='b')
    def test_budget(self):
        with self.assertRaises(ValueError): p.compare([row('a'),row('b',seconds=21)],budget=20,baseline='a',challenger='b')
    def test_leakage(self):
        with self.assertRaises(ValueError): p.compare([row('a'),row('b'),row('a',split='train')],budget=20,baseline='a',challenger='b')
    def test_duplicate(self):
        a=row('a'); b=row('b'); b['output_sha256']=a['output_sha256']
        with self.assertRaises(ValueError): p.compare([a,b],budget=20,baseline='a',challenger='b')
    def test_protocol(self):
        a=row('a'); b=row('b'); b['hardware']='gpu2'
        with self.assertRaises(ValueError): p.compare([a,b],budget=20,baseline='a',challenger='b')
    def test_nan(self):
        with self.assertRaises(ValueError): p.compare([row('a'),row('b',score=float('nan'))],budget=20,baseline='a',challenger='b')
    def test_router(self):
        r=[row('wan5b',split='validation',score=.8),row('ltx25',split='validation',score=.7),row('ltx25',split='test',score=1)]
        self.assertEqual(p.route('text',{'wan5b':True,'ltx25':True},r,budget=20)['selected'],'wan5b')
    def test_router_missing(self):
        with self.assertRaises(ValueError): p.route('text',{'wan5b':True,'ltx25':True},[row('wan5b',split='validation')],budget=20)
class Workflow(unittest.TestCase):
    def setUp(self):
        self.graph={'1':{'class_type':'CLIPTextEncode','inputs':{'text':'old'}},'2':{'class_type':'KSampler','inputs':{'seed':0}}}; self.bind=dict(allowed_classes=['CLIPTextEncode','KSampler'],prompt_node='1',seed_node='2',prompt='new',seed=42)
    def test_prepare(self):
        g=w.prepare(self.graph,**self.bind); self.assertEqual(g['1']['inputs']['text'],'new'); self.assertEqual(g['2']['inputs']['seed'],42); self.assertEqual(self.graph['2']['inputs']['seed'],0)
    def test_unapproved(self):
        self.graph['3']={'class_type':'RemoteAPI','inputs':{}}
        with self.assertRaises(ValueError): w.prepare(self.graph,**self.bind)
    def test_requires_approval(self):
        with self.assertRaises(PermissionError): w.submit(self.graph,**self.bind)
    def test_submission(self):
        with patch('workflow.request',return_value={'prompt_id':'a'*8+'-aaaa-aaaa-aaaa-'+'a'*12}) as mocked:
            result=w.submit(self.graph,approved=True,**self.bind); self.assertEqual(len(result['workflow_sha256']),64); self.assertEqual(mocked.call_count,1)
    def test_bad_binding(self):
        self.graph['2']['inputs']['seed']=['1',0]
        with self.assertRaises(ValueError): w.prepare(self.graph,**self.bind)
    def test_path(self):
        with self.assertRaises(ValueError): w.request('/anything')
    def test_bad_receipt(self):
        with patch('workflow.request',return_value={'prompt_id':'oops'}) as mocked:
            with self.assertRaises(ValueError): w.submit(self.graph,approved=True,**self.bind)
            self.assertEqual(mocked.call_count,1)
if __name__=='__main__': unittest.main()
