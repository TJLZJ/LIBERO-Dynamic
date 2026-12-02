"""Offline held-out-frame prediction diagnostic; not a simulator success score."""
import argparse
import base64
import io
import json
from pathlib import Path
import numpy as np
import jax
import orbax.checkpoint as ocp
from train import parameter_group
from rtc import prefix_weights
from PIL import Image
from libero_config import LiberoDataset
from policy_server import Runtime

p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
metadata=ocp.PyTreeCheckpointer().metadata(a.checkpoint/'params')
groups={}
for path,value in jax.tree_util.tree_flatten_with_path(metadata)[0]:
    group=parameter_group(path);dtype=str(value.dtype)
    groups.setdefault(group,set()).add(dtype)
assert set(groups)=={'vision','language','action_expert','action_projections'}
assert all(dtypes=={'float32'} for dtypes in groups.values())
runtime=Runtime(a.checkpoint)
assert runtime.identity['training_step']==200
sample=LiberoDataset(a.data,runtime.task,runtime.horizon,'val')[0]
request={'episode_id':10000,'request_id':0,'observation_step':0,'state':sample['observation/state'].tolist(),'prompt':sample['prompt']}
for camera in ('image','wrist_image'):
    buffer=io.BytesIO();Image.fromarray(sample['observation/'+camera]).save(buffer,format='PNG')
    request[camera]=base64.b64encode(buffer.getvalue()).decode()
results={};actions={}
for mode in ('sync','async','rtc'):
    runtime.reset(10000)
    prefix=np.zeros((10,7),np.float32);prefix[:,6]=-1
    if mode=='rtc':
        tail=actions['sync'][3:].copy();tail[:,:6]=np.clip(tail[:,:6],-1,1);tail[:,6]=np.where(tail[:,6]>=0,1.,-1.)
        prefix[:7]=tail
    response=runtime.predict({**request,'inference_mode':mode,'action_prefix':prefix.tolist(),'delay_steps':2,'prefix_end':7})
    pred=np.asarray(response['actions']);assert pred.shape==(10,7) and np.isfinite(pred).all()
    actions[mode]=pred
    results[mode]={k:response[k] for k in ('latency_s','preprocess_s','model_s','postprocess_s')}
    results[mode]['shape']=list(pred.shape);results[mode]['finite']=True
np.testing.assert_array_equal(actions['sync'],actions['async'])
assert np.linalg.norm(actions['rtc']-actions['sync'])>1e-6
try:runtime.predict({**request,'inference_mode':'sync'})
except ValueError:stale_rejected=True
else:raise AssertionError('Repeated request was accepted')
runtime.reset(10000)
again=runtime.predict({**request,'inference_mode':'sync'})
np.testing.assert_array_equal(actions['sync'],np.asarray(again['actions']))
weights=np.asarray(prefix_weights(2,7,10))
np.testing.assert_allclose(weights[:2],1.,atol=1e-7)
np.testing.assert_array_equal(weights[7:],np.zeros(3))
assert np.all((weights[2:7]>0)&(weights[2:7]<1))
a.output.parent.mkdir(parents=True,exist_ok=True)
result={'diagnostic_only':True,'simulator_rollouts':0,'checkpoint_id':runtime.identity['checkpoint_id'],
        'training_step':runtime.identity['training_step'],'task':runtime.task,'results':results,
        'stored_parameter_dtypes':{k:sorted(v) for k,v in groups.items()},'rtc_prefix_weights_d2':weights.tolist(),
        'reset_reproduces_prediction':True,
        'sync_async_same_rng_identical':True,'rtc_changes_prediction':True,'stale_request_rejected':stale_rejected}
a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
