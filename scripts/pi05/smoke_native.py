"""Diagnostic only: native physics/controller contract with synthetic zero actions.

This does not measure learned-policy success. Run through Slurm/run_sim.sh.
"""
import argparse
import copy
import json
from pathlib import Path
import random
import numpy as np
from evaluate import Episode
from realtime_eval.runner import build_parser
import eval_dynamic_libero_style as legacy

class ZeroPolicy:
    metadata={'model_name':'diagnostic_zero','action_horizon':10,'action_dim':7}
    def observation(self,obs,language):return {}
    def call(self,path,data):
        if path=='/reset':return {}
        actions=np.zeros((10,7));actions[:,6]=-1
        return {'actions':actions.tolist(),'episode_id':data['episode_id'],'request_id':data['request_id'],'latency_s':0.}

p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
root=Path(__file__).resolve().parents[2];results=[];initial=None
for execution in (3,10):
    for mode in ('sync','async','rtc'):
        output=a.output/f'{mode}-e{execution}'
        args=build_parser().parse_args(['--output-dir',str(output),'--empty-action','zero','--max-steps','12',
            '--no-save-videos','--latency-source','fixed','--calibrated-latency-seconds','0.1'])
        legacy.apply_reviewed_old_physics_profile(args)
        args.seed=0;args.init_state_id=0;args.control_mode='sync_hold'
        args.http_policy=ZeroPolicy();args.comparison_mode=mode;args.execution=execution;args.episode_id=10000
        source=root/'libero/libero/dynamic_configs'
        paths=legacy.write_effective_config_files(source,output,['l1'],args)
        items=legacy.build_items(source,['l1'],[0],keep_static_support_contact=True,
                                static_support_clearance_m=.001,config_path_by_level=paths)
        item=copy.deepcopy(next(i for i in items if i['suite']=='libero_spatial' and i['task_id']==0))
        random.seed(0);np.random.seed(0)
        episode=Episode(item,args);result=episode.run()
        if result['status']!='ok':raise RuntimeError(result['error_traceback'])
        assert result['steps']==12 and abs(result['policy_rollout_sim_time_s']-.6)<1e-8
        h=episode.initial_state_sha256
        if initial is None:initial=h
        assert initial==h,'Modes/E have different physical initial states'
        result['diagnostic_only']=True;result['policy']='synthetic_zero_not_pi05';result['initial_state_sha256']=h
        Path(result['manifest']).write_text(json.dumps(result,indent=2));results.append(result)
a.output.mkdir(exist_ok=True,parents=True)
(a.output/'diagnostic.json').write_text(json.dumps({'diagnostic_only':True,'episodes':len(results),
    'six_initial_states_match':True,'world_steps_each':12,'world_seconds_each':.6,'results':results},indent=2))
print('NATIVE_CONTROLLER_DIAGNOSTIC_PASSED',flush=True)
