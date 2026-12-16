import unittest,tempfile,subprocess,shutil,sys
from pathlib import Path
from unittest.mock import patch
from skellvision import *
class Tests(unittest.TestCase):
    def test_plan(self): self.assertEqual(plan('skull',42)['frames'],121)
    def test_bad_prompt(self):
        for p in ('',' ', '\x00','x'*4001):
            with self.assertRaises(ValueError): plan(p,0)
    def test_bad_seed(self):
        for seed in (-1,2**31,True):
            with self.assertRaises(ValueError): plan('x',seed)
    def test_bad_frames(self):
        for f in (0,16,122,125):
            with self.assertRaises(ValueError): plan('x',0,f)
    def test_bad_size(self):
        with self.assertRaises(ValueError): plan('x',0,size='1920*1080')
    def test_command(self):
        c=command(plan('--evil; echo hi',7,17),'.','weights','result.mp4')
        self.assertIn('--prompt=--evil; echo hi',c); self.assertIn('--base_seed',c); self.assertIn('17',c)
    def test_image(self): self.assertIn('--image',command(plan('x',0,image='a.jpg'),'.','w','o'))
    def test_bad_job(self):
        j=plan('x',0); j['model']='ltx'
        with self.assertRaises(ValueError): command(j,'.','w','o')
    def test_requires_approval(self):
        with self.assertRaises(PermissionError): run(plan('x',0),'.','w','o.mp4')
    def test_missing_weights(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError): run(plan('x',0),d,d,Path(d)/'o.mp4',allow_local=True)
    def test_cpu_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); (p/'generate.py').touch(); (p/'test.safetensors').touch()
            with patch('skellvision.hardware',return_value=[]),self.assertRaises(RuntimeError): run(plan('x',0),p,p,p/'o.mp4',allow_local=True)
    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'o.mp4'; p.write_bytes(b'keep')
            with self.assertRaises(ValueError): run(plan('x',0),d,d,p,allow_local=True)
            self.assertEqual(p.read_bytes(),b'keep')
    def test_dataset(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); records=[]
            for i,s in enumerate(('train','validation','test')):
                (p/str(i)).write_bytes(bytes([i])); records.append(dict(file=str(i),split=s,group=s,rights='owned',provenance='synthetic fixture'))
            self.assertEqual(audit_dataset(p,records),{'train':1,'validation':1,'test':1})
            for key,val in [('rights','unknown'),('group','train'),('file','0'),('file','../outside')]:
                bad=[dict(x) for x in records]; bad[1][key]=val
                with self.assertRaises(ValueError): audit_dataset(p,bad)
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg unavailable')
    def test_actual_video_probe(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'fixture.mp4'; subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=c=green:s=64x64:r=24','-frames:v','17','-c:v','libx264',str(p)],check=True)
            self.assertEqual(int(probe(p)['nb_read_frames']),17)
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg unavailable')
    def test_worker_pipeline_synthetic(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); (p/'test.safetensors').touch()
            (p/'generate.py').write_text('import sys,subprocess\na=sys.argv\nsubprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","color=c=green:s=64x64:r=24","-frames:v",a[a.index("--frame_num")+1],"-c:v","libx264",a[a.index("--save_file")+1]],check=True)\n')
            with patch('skellvision.hardware',return_value=[{'vram_mib':24576}]):
                result=run(plan('x',0,17),p,p,p/'out.mp4',allow_local=True)
            self.assertEqual(result['sha256'],sha256(p/'out.mp4')); self.assertEqual(int(result['frames']['nb_read_frames']),17)
if __name__=='__main__': unittest.main()
