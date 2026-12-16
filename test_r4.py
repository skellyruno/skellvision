import json,unittest
import cv2,numpy as np,torch
from r4_latent import ReferenceLatent,corpus,warp,evaluate
from r4_qualify import flow_pair,motion_audit,hardware_plan,decode_intent
from director import SceneMemory
class R4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(2)
    def test_corpus_determinism(self):
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(corpus(4,9),corpus(4,9))))
    def test_split(self): self.assertFalse(torch.equal(corpus(4,9)[0],corpus(4,10)[0]))
    def test_zero_motion(self):
        ref,m,_=corpus(3,9); self.assertTrue(torch.allclose(warp(ref,m*0),ref.expand(-1,5,-1,-1),atol=1e-6))
    def test_gradient(self):
        ref,m,target=corpus(3,9)
        for temporal in (False,True):
            model=ReferenceLatent(temporal); p=model(ref,m); self.assertEqual(p.shape,target.shape); (p-target).square().mean().backward(); self.assertTrue(all(x.grad is not None and torch.isfinite(x.grad).all() for x in model.parameters()))
    def test_flow_translation(self):
        a=np.random.default_rng(8).integers(0,256,(128,128),dtype=np.uint8); a=cv2.GaussianBlur(a,(5,5),1)
        b=cv2.warpAffine(a,np.float32([[1,0,3],[0,1,-2]]),(128,128)); r=flow_pair(a,b)
        self.assertGreater(r['coverage'],.3); np.testing.assert_allclose(r['median_xy'],[3,-2],atol=.3)
    def test_flow_flat(self):
        a=np.zeros((64,64),np.uint8); self.assertIsNone(flow_pair(a,a)['median_xy'])
    def test_flow_bad_dtype(self):
        with self.assertRaises(ValueError): flow_pair(np.zeros((64,64)),np.zeros((64,64)))
    def test_acceleration_proxy(self):
        a=np.random.default_rng(9).integers(0,256,(128,128),dtype=np.uint8); a=cv2.GaussianBlur(a,(5,5),1)
        frames=np.stack([cv2.warpAffine(a,np.float32([[1,0,k],[0,1,0]]),(128,128)) for k in (0,1,4)])
        r=motion_audit(frames); self.assertFalse(r['physical_validation']); np.testing.assert_allclose(r['global_acceleration_proxy'],[[2,0]],atol=.4)
    def test_hardware_plan(self): self.assertFalse(hardware_plan()['pretrained_allowed'])
    def test_intent_roundtrip(self):
        m=SceneMemory(); m.remember('hero','a'*64,'reference'); p=m.intent('s1',['hero'],'shot'); self.assertEqual(decode_intent(json.dumps(p).encode()),p)
    def test_intent_permission(self):
        p=SceneMemory().intent('s1',[],'shot'); p['network_allowed']=True
        with self.assertRaises(ValueError): decode_intent(json.dumps(p).encode())
    def test_duplicate(self):
        with self.assertRaises(ValueError): decode_intent(b'{"schema":1,"schema":1}')
    def test_nonfinite(self):
        with self.assertRaises(ValueError): decode_intent(b'{"schema":NaN}')

class UpstreamTests(unittest.TestCase):
    def test_explicit_approval(self):
        from r4_upstream import qualify_wan
        with self.assertRaises(PermissionError): qualify_wan({},'.','a'*40,'.',[],'new.mp4')
    def test_bad_revision(self):
        from r4_upstream import pinned_checkout
        with self.assertRaises(ValueError): pinned_checkout('.','main')

if __name__=='__main__': unittest.main()
