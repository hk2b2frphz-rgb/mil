import importlib.util, json, subprocess, sys, tempfile, threading, time, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def module(name, rel):
    spec=importlib.util.spec_from_file_location(name,ROOT/rel);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
api=module('api_test','local-llm/python/api_test.py')
serve=module('serve','local-llm/python/serve.py')
evalmod=module('evaluate','local-llm/sample/evaluate.py')
report=module('report','local-llm/python/report.py')
supervisor=module('supervise','local-llm/python/supervise.py')
download=module('download','local-llm/python/download_model.py')

class MockAPI(BaseHTTPRequestHandler):
    requests=[]
    def log_message(self,*args):pass
    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.requests.append(body)
        if body.get('tools') and body.get('tool_choice')=='required':
            message={'role':'assistant','content':None,'tool_calls':[{'id':'call_add','type':'function','function':{'name':'add','arguments':'{"a":17,"b":25}'}}]}
        else: message={'role':'assistant','content':'答えは42です。実験を再現するには乱数、依存関係、データを固定します。'}
        self.send_response(200)
        self.send_header('Content-Type','text/event-stream' if body.get('stream') else 'application/json');self.end_headers()
        if body.get('stream'):
            chunks=[{'choices':[{'delta':{'role':'assistant'}}]}, {'choices':[{'delta':{'reasoning_content':'考えます'}}]}, {'choices':[{'delta':{'content':message['content']}}]}, {'choices':[], 'usage':{'completion_tokens':30}}]
            for c in chunks:self.wfile.write(b'data: '+json.dumps(c,ensure_ascii=False).encode()+b'\n\n')
            self.wfile.write(b'data: [DONE]\n\n')
        else:self.wfile.write(json.dumps({'choices':[{'message':message}]}).encode())

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): (ROOT/".local").mkdir(exist_ok=True)
    def test_api_tool_roundtrip_stream_benchmark(self):
        MockAPI.requests=[];s=ThreadingHTTPServer(('127.0.0.1',0),MockAPI)
        t=threading.Thread(target=s.serve_forever,daemon=True);t.start()
        try:
            with tempfile.TemporaryDirectory(dir=ROOT/'.local') as d:
                r=api.run('http://127.0.0.1:'+str(s.server_port),Path(d),2)
                self.assertEqual(r['status'],'passed');self.assertEqual(len(r['measurements']),2)
                self.assertEqual(r['measurements'][0]['completion_tokens'],30)
                self.assertIn('tool',[m['role'] for m in MockAPI.requests[-1]['messages']])
                self.assertTrue((Path(d)/'inference.md').exists())
        finally:s.shutdown();s.server_close()
    def test_command_q5_dflash_optin_and_q4(self):
        cmd=serve.command({});self.assertIn('/models/Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf',cmd);self.assertNotIn('-md',cmd)
        cmd=serve.command({'QUANT':'Q4','DFLASH':'1','CTX':'4096'});self.assertIn('draft-dflash',cmd);self.assertIn('4096',cmd)
        with self.assertRaises(ValueError):serve.command({'QUANT':'Q8'})
    def test_evaluation_and_invalid_output(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.local') as d:
            p=Path(d)/'candidate.py'
            p.write_text('import json,sys\nprint(json.dumps([2*x+1 for x in json.load(sys.stdin)]))\n')
            self.assertEqual(evalmod.score(p),0)
            p.write_text('print("[NaN]")\n')
            with self.assertRaises(ValueError):evalmod.score(p)
            self.assertGreater(evalmod.score(ROOT/'local-llm/sample/candidate.py'),0)
    def test_wall_time_terminates_group(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.local') as d:
            start=time.monotonic();status=supervisor.supervise([sys.executable,'-c','import time;time.sleep(30)'],.2,Path(d))
            self.assertEqual(status,2);self.assertLess(time.monotonic()-start,5)
            self.assertEqual(json.loads((Path(d)/'research-status.json').read_text())['reason'],'time_limit')
    def test_report_and_digest(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.local') as d:
            p=Path(d)/'log';p.write_text('{"run":1,"status":"keep","metric":1,"description":"base"}\n{')
            self.assertIn('| 1 | keep |',report.render(report.rows(p)))
            self.assertTrue(download.valid(p,p.stat().st_size,download.digest(p)))
            self.assertFalse(download.valid(p,1,'bad'))
if __name__=='__main__':
    (ROOT/'.local').mkdir(exist_ok=True);unittest.main()
