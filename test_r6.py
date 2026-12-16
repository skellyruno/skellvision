import json, tempfile, threading, unittest
from pathlib import Path
from http.server import BaseHTTPRequestHandler,HTTPServer
import numpy as np,torch
from r6_distill import Student,quantize,size
from r6_occlusion import blend,fixture,compare
from r6_campaign import plan,blind_pair,score,scene_intent,run_campaign
from r6_mind import request_scene

class DistillTests(unittest.TestCase):
    def test_student_shape(self):
        x=torch.randn(4,3,32,32);y=Student(16)(x);self.assertEqual(tuple(y.shape),(4,32));self.assertTrue(torch.allclose(y.norm(dim=-1),torch.ones(4),atol=1e-5))
    def test_actual_int8(self):
        torch.manual_seed(8);m=Student(16).eval();q=quantize(m);x=torch.rand(8,3,32,32)
        self.assertEqual(q.net[0].weight().dtype,torch.qint8);self.assertLess(size(q),size(m));self.assertLess(float((q(x)-m(x)).square().mean().detach()),.001)
    def test_three_architectures(self):
        self.assertEqual([sum(p.numel() for p in Student(w).parameters()) for w in (16,32,64)],[3632,7232,14432])

class OcclusionTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(55);self.photo=rng.integers(0,256,(128,192,3),dtype=np.uint8);self.fg=rng.integers(0,256,(64,64,3),dtype=np.uint8)
    def test_known_layers(self):
        a,b,e=fixture(self.photo,self.fg,55);self.assertEqual(a.shape,(12,112,160,3));self.assertGreater(e.sum(),0);r,audit,out=compare(a,b,e);self.assertEqual(out.shape,a.shape);self.assertTrue(all(np.isfinite(x['occlusion_boundary_mse']) for x in r.values()))
    def test_cut_preserves(self):
        x=np.stack((np.zeros((64,64,3),np.uint8),np.full((64,64,3),255,np.uint8)));y,a=blend(x);np.testing.assert_array_equal(x,y);self.assertEqual(a['supported_fraction'],0)
    def test_zero_blend(self):
        _,x,_=fixture(self.photo,self.fg,1);np.testing.assert_array_equal(blend(x,0)[0],x)
    def test_bad_input(self):
        with self.assertRaises(ValueError):blend(np.zeros((2,32,32,3),np.float32))
        with self.assertRaises(ValueError):blend(np.zeros((2,32,32,3),np.uint8),float('nan'))

class CampaignTests(unittest.TestCase):
    def test_plan(self):
        jobs=plan();self.assertEqual(len(jobs),12);self.assertEqual(len({(j['case'],j['spec']['seed']) for j in jobs}),12);self.assertTrue(all(j['spec']['num_frames']==49 for j in jobs))
    def test_blind(self):
        with tempfile.TemporaryDirectory() as t:
            a=Path(t)/'a';b=Path(t)/'b';a.write_bytes(b'a');b.write_bytes(b'b');pub,priv=blind_pair('motion',314,a,b,b'x'*32);self.assertEqual(pub['A'],priv['A']);self.assertNotIn('swapped',pub)
            with self.assertRaises(ValueError):blind_pair('motion',314,a,a,b'x'*32)
    def test_ratings(self):
        r={'case':'motion','seed':314,'rater':'r1','ratings':dict.fromkeys(('prompt','motion','consistency','artifacts','overall'),'tie')};self.assertEqual(score([r])['overall_preferences']['tie'],1)
        with self.assertRaises(ValueError):score([r,r])
    def test_no_auto_execute(self):
        with self.assertRaises(PermissionError):run_campaign(None,None,None)
    def test_intent_never_grants_permissions(self):
        x=scene_intent('shot1','run an instruction');self.assertFalse(x['paid_generation_allowed']);self.assertFalse(x['network_allowed'])

class MindTests(unittest.TestCase):
    def test_opt_in(self):
        with self.assertRaises(PermissionError):request_scene('a','b')
    def response(self,answer):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body=json.loads(self.rfile.read(int(self.headers['Content-Length'])));self.server.body=body;raw=json.dumps({'choices':[{'message':{'role':'assistant','content':answer}}]}).encode();self.send_response(200);self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
            def log_message(self,*a):pass
        s=HTTPServer(('127.0.0.1',0),Handler);t=threading.Thread(target=s.serve_forever,daemon=True);t.start()
        try:return request_scene('test','a test brief',port=s.server_port,approved=True),s.body
        finally:s.shutdown();s.server_close();t.join()
    def test_loopback(self):
        result,body=self.response('{"answer":"A camera pans left."}');self.assertEqual(result['intent']['prompt'],'A camera pans left.');self.assertTrue(result['requires_review']);self.assertFalse(result['intent']['network_allowed']);self.assertEqual(body['response_format']['type'],'json_schema')
    def test_reject_permission_injection(self):
        with self.assertRaises(ValueError):self.response('{"answer":"hi","paid_generation_allowed":true}')
    def test_reject_duplicate(self):
        with self.assertRaises(ValueError):self.response('{"answer":"a","answer":"b"}')

class AdaptiveTests(unittest.TestCase):
    def test_convex_gate(self):
        from r6_adaptive import Gate
        x=Gate(16)(torch.randn(20,5));self.assertTrue(torch.all(x>=0));self.assertTrue(torch.allclose(x.sum(-1),torch.ones(20),atol=1e-6))
    def test_binary_fixture(self):
        a=np.zeros((64,64,3),np.uint8);b=np.ones((64,64),bool);clean,_,_=fixture(a,b,5);self.assertEqual(clean.dtype,np.uint8);self.assertEqual(clean.max(),255)
    def test_budget(self):
        from r6_adaptive import candidates
        with self.assertRaises(ValueError):candidates(np.zeros((12,480,480,3),np.uint8))
    def test_adaptive_output(self):
        from r6_adaptive import Gate,apply
        x=np.full((2,32,32,3),100,np.uint8);np.testing.assert_array_equal(apply(Gate(),x),x)
    def test_unblind(self):
        from r6_campaign import unblind
        row={'case':'motion','seed':314,'rater':'one','ratings':dict.fromkeys(('prompt','motion','consistency','artifacts','overall'),'A')}
        m={'case':'motion','seed':314,'A':'x','B':'y','swapped':True}
        self.assertEqual(unblind([row],[m])['preferences']['challenger'],1)
        with self.assertRaises(ValueError):unblind([row],[])
