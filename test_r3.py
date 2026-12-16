import unittest,tempfile
from pathlib import Path
import numpy as np
import torch
from director import *
import native

class DirectorTests(unittest.TestCase):
    def test_memory_roundtrip(self):
        m=SceneMemory(); m.remember('runo','a'*64,'black coat'); n=SceneMemory.load(m.snapshot()); self.assertEqual(m.snapshot(),n.snapshot()); self.assertFalse(n.intent('s1',['runo'],'walk')['network_allowed'])
    def test_memory_immutable(self):
        m=SceneMemory();m.remember('runo','a'*64,'coat');self.assertRaises(ValueError,m.remember,'runo','b'*64,'new')
    def test_memory_invalid(self):
        self.assertRaises(ValueError,SceneMemory.load,'{"schema":2,"characters":{}}');self.assertRaises(ValueError,SceneMemory().remember,'../a','a'*64,'x')
    def test_manifest(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'weight';p.write_bytes(b'a'); r={'path':'weight','sha256':sha256(p)};self.assertFalse(qualify_manifest(t,[r])['execution_qualified']);p.write_bytes(b'b');self.assertRaises(ValueError,qualify_manifest,t,[r])
    def test_manifest_traversal(self):
        with tempfile.TemporaryDirectory() as t:self.assertRaises(ValueError,qualify_manifest,t,[{'path':'../file','sha256':'a'*64}])
    def test_manifest_symlink(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'x';p.write_bytes(b'a'); (Path(t)/'y').symlink_to(p);self.assertRaises(ValueError,qualify_manifest,t,[{'path':'y','sha256':sha256(p)}])
    def test_beat(self):
        x=np.zeros(16000);x[4000:4160]=.9;x[8000:8160]=.9;self.assertEqual(beat_candidates(x,8000),[.5,1.])
    def test_beat_invalid(self):self.assertRaises(ValueError,beat_candidates,[float('nan')],8000)
    def test_long_plan(self):
        s=shots(601,[6.1,12.2]);self.assertEqual(s[0]['end'],6.1);self.assertEqual(s[-1]['end'],601);self.assertTrue(all(a['end']==b['start'] for a,b in zip(s,s[1:])))
    def test_short_plan(self):self.assertEqual(shots(.1)[-1]['end'],.1)
    def test_plan_invalid(self):self.assertRaises(ValueError,shots,0);self.assertRaises(ValueError,shots,10,[float('nan')])
    def test_flicker(self):
        x=np.array([.3,.38,.3,.38,.3],np.float32)[:,None,None]*np.ones((5,8,8),np.float32); y,r=repair_exposure(x);self.assertTrue(r['accepted']);self.assertLess(r['after']['exposure_jump'],r['before']['exposure_jump']);self.assertLessEqual(float(np.max(np.abs(y-x))),.040001)
    def test_frames_invalid(self):self.assertRaises(ValueError,motion_metrics,np.ones((3,2,2))*2)

class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)
    def test_data_reproducible(self):
        a,v=native.data(8,2); b,w=native.data(8,2);self.assertTrue(torch.equal(a,b));self.assertFalse(torch.equal(a,native.data(8,3)[0])); self.assertEqual(a.shape,(8,4,16,16))
    def test_schedule(self):
        s=native.schedule('cpu');self.assertTrue(bool((s[:-1]>s[1:]).all()));self.assertLess(float(s[-1]),.001)
    def test_forward_backward(self):
        for hybrid in (False,True):
            m,stats=native.train(hybrid,2,10,'cpu');self.assertTrue(np.isfinite(stats['last_loss']));self.assertEqual(stats['updates'],2)
    def test_sample_reproducible(self):
        model=native.Denoiser(True).eval();_,v=native.data(2,4);a=native.sample(model,v,5);b=native.sample(model,v,5);self.assertTrue(torch.equal(a,b));self.assertTrue(native.score(a,v)['finite']);self.assertLessEqual(float(a.abs().max()),1.)
    def test_quantization(self):
        m=native.Denoiser(True);p,s=native.compress(m);r=native.restore(native.Denoiser(True),p);self.assertLess(s['int8_payload_bytes'],s['float_bytes']/3);self.assertLess(max(float((v-r.state_dict()[k]).abs().max()) for k,v in m.state_dict().items()),.005)

if __name__=='__main__': unittest.main()
