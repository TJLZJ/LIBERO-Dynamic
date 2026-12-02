"""Contract tests for elapsed control ticks, action origins and paired requests."""
import unittest
from types import SimpleNamespace
import numpy as np
from controlled import ControlledController,HTTPPolicy
from http.server import BaseHTTPRequestHandler,HTTPServer
from unittest import mock
import json
import threading
from realtime_eval.control import ActionRuntime

class Policy:
    metadata={}
    def __init__(self):self.requests=[]
    def observation(self,obs,language):return {}
    def call(self,path,data):
        if path=='/reset':return {}
        self.requests.append(data)
        a=np.zeros((10,7));a[:,0]=np.arange(10)/10;a[:,1]=data['request_id']/10;a[:,6]=-1
        return {'actions':a,'episode_id':data['episode_id'],'request_id':data['request_id'],'latency_s':.01}

class ControllerTest(unittest.TestCase):
    def run_mode(self,mode,e,steps):
        policy=Policy();controller=ControlledController(policy,'task',mode,e,10000);controller.reset()
        runtime=ActionRuntime(7,empty_action='zero');out=[]
        for step in range(steps):
            packet=SimpleNamespace(obs={},step_idx=step,episode_id='pair')
            controller.tick(packet,runtime);action,original,source,underflow,*_=runtime.next_action()
            out.append(None if underflow else action)
        return out,policy.requests
    def test_sync_counts_hold_and_exec(self):
        out,requests=self.run_mode('sync',3,10)
        self.assertEqual([r['observation_step'] for r in requests],[0,5])
        self.assertEqual([i for i,x in enumerate(out) if x is None],[0,1,5,6])
        np.testing.assert_allclose([x[0] for x in out if x is not None],[0,.1,.2,0,.1,.2])
    def test_async_retains_old_tail_and_drops_stale_prefix(self):
        out,requests=self.run_mode('async',3,6)
        self.assertEqual([r['observation_step'] for r in requests],[0,3])
        np.testing.assert_allclose([x[0] for x in out[2:]],[.2,.3,.4,.2])
        np.testing.assert_allclose(np.asarray(requests[1]['action_prefix'])[:7,0],np.arange(3,10)/10)
        self.assertEqual(requests[1]['prefix_end'],7)
    def test_h_equals_e_exhaustion_holds_robot(self):
        for mode in ('async','rtc'):
            out,requests=self.run_mode(mode,10,20)
            self.assertEqual([i for i,x in enumerate(out) if x is None],[0,1,10,11])
            self.assertEqual(requests[1]['prefix_end'],2)
            self.assertTrue(np.all(np.asarray(requests[1]['action_prefix'])==0))
    def test_rtc_prefix_matches_every_committed_action_dimension(self):
        for execution in (3,10):
            policy=Policy();controller=ControlledController(policy,'task','rtc',execution,10000);controller.reset()
            runtime=ActionRuntime(7,empty_action='zero');executed=[]
            for step in range(24):
                controller.tick(SimpleNamespace(obs={},step_idx=step,episode_id='pair'),runtime)
                executed.append(runtime.next_action()[0])
            for request in policy.requests:
                start=request['observation_step']
                np.testing.assert_array_equal(np.asarray(request['action_prefix'])[:2],executed[start:start+2])

    def test_old_tail_keeps_prediction_origin(self):
        controller=ControlledController(Policy(),'task','async',3,10000);controller.reset()
        runtime=ActionRuntime(7,empty_action='zero');origins=[];observed=[]
        for step in range(6):
            ready=controller.tick(SimpleNamespace(obs={},step_idx=step,episode_id='pair'),runtime)
            origins.append(ready[0].chunk_id if ready else None)
            observed.append(ready[0].obs_step_idx if ready else None)
            runtime.next_action()
        self.assertEqual(origins,[None,None,0,0,0,1])
        self.assertEqual(observed,[None,None,0,0,0,3])

    def test_http_ignores_environment_proxy(self):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                body=json.dumps({'action_dim':7,'action_horizon':10}).encode()
                self.send_response(200);self.send_header('Content-Length',str(len(body)))
                self.end_headers();self.wfile.write(body)
            def log_message(self,*args):pass
        with HTTPServer(('127.0.0.1',0),Handler) as server:
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            try:
                with mock.patch('urllib.request.getproxies',return_value={'http':'http://127.0.0.1:1'}),mock.patch('urllib.request.proxy_bypass',return_value=False):
                    policy=HTTPPolicy(f'http://127.0.0.1:{server.server_port}')
                    self.assertEqual(policy.metadata['action_dim'],7)
            finally:server.shutdown();thread.join()

    def test_rng_and_observation_pairing(self):
        _,async_requests=self.run_mode('async',3,12);_,rtc_requests=self.run_mode('rtc',3,12)
        self.assertEqual([(r['episode_id'],r['observation_step']) for r in async_requests],
                         [(r['episode_id'],r['observation_step']) for r in rtc_requests])

if __name__=='__main__':unittest.main()
