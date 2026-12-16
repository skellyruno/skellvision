import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import cv2,numpy as np
from r5_video import check_video,decode_video,refine,temporal_features,paired_metrics,spatial
from r5_pretrained import verify_model,generation_spec,generate

class R5(unittest.TestCase):
    def clip(self):
        rng=np.random.default_rng(4); a=rng.integers(40,210,(64,64,3),dtype=np.uint8);a=cv2.GaussianBlur(a,(7,7),1.4)
        return np.stack([np.roll(a,i,axis=1) for i in range(8)])
    def model(self,p):
        (p/'model_index.json').write_text('{"_class_name":"WanPipeline"}');(p/'a.safetensors').write_bytes(b'fixture-not-real-weights');return {x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in p.iterdir()}
    def test_video_bounds(self):
        for x in (np.zeros((1,64,64,3),np.uint8),np.zeros((3,64,64),np.uint8),np.zeros((3,64,64,3),np.float32)):
            with self.assertRaises(ValueError):check_video(x)
    def test_identity(self):
        a=self.clip();b,_=refine(a,alpha=0,spatial_mix=0);np.testing.assert_array_equal(a,b)
    def test_cut(self):
        a=np.stack([np.zeros((64,64,3),np.uint8),np.full((64,64,3),255,np.uint8)]);b,audit=refine(a);np.testing.assert_array_equal(a,b);self.assertEqual(audit['cut_pairs'],1)
    def test_denoise(self):
        a=self.clip();b=np.clip(a.astype(np.float32)+np.random.default_rng(5).normal(0,5,a.shape),0,255).astype(np.uint8);c,_=refine(b,alpha=1,spatial_mix=0);self.assertLess(paired_metrics(a,c)['mse'],paired_metrics(a,b)['mse'])
    def test_metric_exact(self): self.assertEqual(paired_metrics(self.clip(),self.clip()),{'mse':0.,'psnr_db':None,'temporal_delta_mae':0.})
    def test_metric_shape(self):
        with self.assertRaises(ValueError):paired_metrics(self.clip(),self.clip()[:2])
    def test_bad_params(self):
        with self.assertRaises(ValueError):refine(self.clip(),alpha=float('nan'))
    def test_real_decode_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'test.avi';w=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),12,(64,64));self.assertTrue(w.isOpened())
            for a in self.clip():w.write(cv2.cvtColor(a,cv2.COLOR_RGB2BGR))
            w.release();a,fps=decode_video(path,limit=4,stride=2,edge=64);self.assertEqual(a.shape,(4,64,64,3));self.assertEqual(fps,6)
    def test_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);m=self.model(p);self.assertEqual(verify_model(p,m),p.resolve());(p/'a.safetensors').write_bytes(b'bad')
            with self.assertRaises(ValueError):verify_model(p,m)
    def test_manifest_incomplete(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);m=self.model(p);(p/'unexpected.json').write_text('{}')
            with self.assertRaises(ValueError):verify_model(p,m)
    def test_manifest_executable(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);self.model(p);(p/'code.py').write_text('pass');m={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in p.iterdir()}
            with self.assertRaises(ValueError):verify_model(p,m)
    def test_manifest_symlink(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);m=self.model(p);(p/'alias').symlink_to(p/'a.safetensors')
            with self.assertRaises(ValueError):verify_model(p,m)
    def test_generation_budget(self):
        self.assertEqual(generation_spec('shot',3,512,288,17,30,'model')['seed'],3)
        for args in [('shot',True,512,288,17,30,'model'),('shot',1,513,288,17,30,'model'),('shot',1,512,288,18,30,'model')]:
            with self.assertRaises(ValueError):generation_spec(*args)
    def test_approval(self):
        with self.assertRaises(PermissionError):generate(None,None,None,None)
    def test_no_cuda(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);m=self.model(p)
            with patch('torch.cuda.is_available',return_value=False):
                with self.assertRaisesRegex(RuntimeError,'CUDA unavailable'):generate(p,m,p/'out',generation_spec('shot',1,512,288,17,30,'model'),approved=True)
            self.assertFalse((p/'out').exists())

class AppearanceTests(unittest.TestCase):
    def test_embedding_shape_norm(self):
        import torch
        from r5_appearance import Appearance
        model=Appearance();z=model(torch.rand(4,3,32,32));self.assertEqual(tuple(z.shape),(4,32));self.assertTrue(torch.allclose(z.norm(dim=-1),torch.ones(4),atol=1e-5))
    def test_retrieval_exact(self):
        import torch
        from r5_appearance import retrieval
        self.assertEqual(retrieval(torch.eye(4),torch.eye(4))['top1'],1.)
    def test_retrieval_ties(self):
        import torch
        from r5_appearance import retrieval
        self.assertEqual(retrieval(torch.ones(4,4),torch.ones(4,4))['top1'],0.)
