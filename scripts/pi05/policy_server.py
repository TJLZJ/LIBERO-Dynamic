"""Stateless-per-request pi0.5 HTTP inference with explicit RTC action prefixes."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler,HTTPServer
import io
import json
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image
from openpi import transforms
from openpi.models import model as model_api
from openpi.shared import nnx_utils, normalize
from libero_config import make_config
from rtc import RTCPolicy
from checkpoint_manifest import verify


class Runtime:
    def __init__(self,checkpoint):
        self.checkpoint = Path(checkpoint)
        self.identity = verify(self.checkpoint)
        meta = json.loads((self.checkpoint/"run.json").read_text())
        self.task,self.horizon = meta["task"],meta["horizon"]
        self.prompt = meta["prompt"]
        cfg = make_config(self.task,self.horizon)
        stats = normalize.load(self.checkpoint/"assets"/self.task)
        dc = cfg.data.create(cfg.assets_dirs,cfg.model)
        self.pre = transforms.compose([*dc.data_transforms.inputs,
            transforms.Normalize(stats,use_quantiles=True),*dc.model_transforms.inputs])
        self.post = transforms.compose([transforms.Unnormalize(stats,use_quantiles=True),*dc.data_transforms.outputs])
        self.normalize_prefix = transforms.Normalize({"actions":stats["actions"]},use_quantiles=True)
        # Constant training dimensions cannot represent a different committed
        # action (notably a fixed gripper command). Do not amplify 1e-6-scale
        # quantile normalization into an unbounded guidance residual.
        self.prefix_mask = np.pad((np.asarray(stats["actions"].q99)-np.asarray(stats["actions"].q01)>1e-6), (0,25))
        model = cfg.model.load(model_api.restore_params(self.checkpoint/"params",dtype=jnp.bfloat16))
        self.standard = nnx_utils.module_jit(model.sample_actions)
        self.rtc = nnx_utils.module_jit(RTCPolicy(model).sample)
        self.episode = None
        self.last_request = -1
        self.stats = {"predictions":0,"errors":0,"resets":0,"checkpoint":str(checkpoint),"latencies_s":[]}

    def reset(self,episode):
        self.episode,self.last_request = int(episode),-1
        self.stats["resets"] += 1

    def predict(self,data):
        started = time.perf_counter()
        episode,request = int(data["episode_id"]),int(data["request_id"])
        if episode != self.episode or request <= self.last_request:
            raise ValueError("Stale or out-of-order episode/request")
        mode = data["inference_mode"]
        if mode not in ("sync","async","rtc"):raise ValueError(mode)
        state = np.asarray(data["state"],np.float32)
        if state.shape != (8,) or not np.isfinite(state).all():raise ValueError("Invalid state")
        sample = {"observation/state":state,"prompt":data["prompt"]}
        if sample["prompt"] != self.prompt:raise ValueError("Task prompt mismatch")
        for camera in ("image","wrist_image"):
            rgb = np.asarray(Image.open(io.BytesIO(base64.b64decode(data[camera]))).convert("RGB"))
            if rgb.shape != (224,224,3):raise ValueError("Expected 224x224 RGB")
            sample["observation/"+camera] = rgb
        obs = self.pre(sample)
        obs = jax.tree.map(lambda x:jnp.asarray(x)[None],obs)
        observation = model_api.Observation.from_dict(obs)
        # Matched noise keyed by episode and observation step, not process request order.
        rng = jax.random.fold_in(jax.random.key(episode),int(data["observation_step"]))
        prepared = time.perf_counter()
        if mode == "rtc":
            prefix = np.asarray(data["action_prefix"],dtype=np.float32)
            if prefix.shape != (self.horizon,7) or not np.isfinite(prefix).all():
                raise ValueError("Invalid RTC prefix")
            prefix = self.normalize_prefix({"actions":prefix})["actions"]
            prefix = np.pad(prefix,((0,0),(0,25)))
            prefix[:,~self.prefix_mask]=0.
            delay,end = int(data["delay_steps"]),int(data["prefix_end"])
            if not 0 <= delay <= end <= self.horizon:
                raise ValueError("Invalid RTC delay/prefix horizon")
            result = self.rtc(rng,observation,jnp.asarray(prefix)[None],delay,end,jnp.asarray(self.prefix_mask),num_steps=10)
        else:
            result = self.standard(rng,observation,num_steps=10)
        result = np.asarray(result[0])  # Synchronize JAX before measuring latency.
        inferred = time.perf_counter()
        actions = self.post({"actions":result,"state":np.asarray(obs["state"][0])})["actions"]
        assert actions.shape == (self.horizon,7) and np.isfinite(actions).all()
        latency = time.perf_counter()-started
        self.last_request = request
        self.stats["predictions"] += 1
        self.stats["latencies_s"].append(latency)
        return {"actions":actions.tolist(),"latency_s":latency,"episode_id":episode,"request_id":request,
                "preprocess_s":prepared-started,"model_s":inferred-prepared,"postprocess_s":time.perf_counter()-inferred}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--port",type=int,default=20955)
    p.add_argument("--run-id",required=True)
    p.add_argument("--ready-file",type=Path)
    args = p.parse_args()
    # Claim the socket before warmup; a conflicting process must fail without
    # ever publishing another job's readiness.
    server = HTTPServer(("127.0.0.1",args.port),BaseHTTPRequestHandler)
    runtime = Runtime(args.checkpoint)
    # Compile both paths before reporting readiness. These synthetic calls are
    # excluded from episode metrics and from deployment latency samples.
    buffer=io.BytesIO();Image.fromarray(np.zeros((224,224,3),dtype=np.uint8)).save(buffer,format="PNG")
    encoded=base64.b64encode(buffer.getvalue()).decode()
    warmup={"episode_id":0,"observation_step":0,"state":[0.]*8,
        "image":encoded,"wrist_image":encoded,"prompt":runtime.prompt,
        "action_prefix":np.zeros((runtime.horizon,7)).tolist(),"delay_steps":2,"prefix_end":runtime.horizon}
    runtime.reset(0)
    warmup_times={}
    for request,mode in enumerate(("sync","rtc")):
        warmup_times[mode]=runtime.predict({**warmup,"request_id":request,"inference_mode":mode})["latency_s"]
    runtime.episode=None;runtime.last_request=-1
    runtime.stats.update(predictions=0,resets=0,latencies_s=[],warmup_s=warmup_times)
    info={"action_dim":7,"action_horizon":runtime.horizon,"control_mode":"delta_eef",
        "rtc_conditioning_supported":True,"model_name":"pi05","task":runtime.task,"prompt":runtime.prompt,"modes":["sync","async","rtc"],
        "run_id":args.run_id,"pid":os.getpid(),"checkpoint":str(runtime.checkpoint.resolve()),
        "checkpoint_id":runtime.identity['checkpoint_id'],"training_step":runtime.identity['training_step']}
    class Handler(BaseHTTPRequestHandler):
        def send(self,data,status=200):
            body = json.dumps(data,allow_nan=False).encode()
            self.send_response(status);self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(body)));self.end_headers();self.wfile.write(body)
        def do_GET(self):
            if self.path == "/info":
                return self.send(info)
            if self.path == "/stats":
                return self.send(runtime.stats)
            self.send({"error":"not found"},404)
        def do_POST(self):
            try:
                data=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/reset":
                    if "episode_id" in data:
                        runtime.reset(data["episode_id"])
                    return self.send({"status":"ok"})
                if self.path == "/predict":
                    return self.send(runtime.predict(data))
                self.send({"error":"not found"},404)
            except Exception as exc:
                import traceback
                traceback.print_exc();runtime.stats["errors"]+=1
                self.send({"error":str(exc)},400)
        def log_message(self,*args):
            pass
    print("PI05_SERVER_READY",args.port,flush=True)
    server.RequestHandlerClass=Handler
    if args.ready_file:
        args.ready_file.write_text(json.dumps(info))
    server.serve_forever()


if __name__ == "__main__":
    main()
