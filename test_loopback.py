import json, threading, unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
import workflow

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.received=body
        if self.server.redirect:
            self.send_response(302); self.send_header('Location','http://127.0.0.1:1/'); self.end_headers(); return
        self.send_response(200); self.end_headers(); self.wfile.write(json.dumps({'prompt_id':'01234567-0123-0123-0123-0123456789ab'}).encode())
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{"fixture":{"status":{"completed":true}}}')

class Loopback(unittest.TestCase):
    def setUp(self):
        self.server=HTTPServer(('127.0.0.1',0),Handler); self.server.redirect=False
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True); self.thread.start()
        self.port=self.server.server_port
    def tearDown(self):
        self.server.shutdown(); self.thread.join(); self.server.server_close()
    def test_http(self):
        graph={'1':{'class_type':'CLIPTextEncode','inputs':{'text':'old'}},'2':{'class_type':'KSampler','inputs':{'seed':1}}}
        receipt=workflow.submit(graph,approved=True,port=self.port,allowed_classes=['CLIPTextEncode','KSampler'],prompt_node='1',seed_node='2',prompt='new',seed=55)
        self.assertEqual(self.server.received['prompt']['2']['inputs']['seed'],55)
        self.assertTrue(workflow.history(receipt['prompt_id'],port=self.port)['fixture']['status']['completed'])
    def test_redirect(self):
        self.server.redirect=True
        with self.assertRaises(RuntimeError): workflow.request('/prompt',port=self.port,data={})
