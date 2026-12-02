"""Native LIBERO physics with paired fixed-d2 Sync/Async/RTC comparisons.

This intentionally does not claim to reproduce the paper's measured-latency
weighted async scheduler. Official initial state 0 and 40 dynamic pre-policy
steps are preserved; only control scheduling and policy are replaced.
"""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
import random
from pathlib import Path
import numpy as np
import yaml
ROOT = Path(__file__).resolve().parents[2]
(ROOT/".tmp").mkdir(exist_ok=True)
os.environ.setdefault("TMPDIR",str(ROOT/".tmp"))
os.environ.setdefault("LIBERO_CONFIG_PATH",str(ROOT/"libero/libero/configs"))
os.environ.setdefault("MUJOCO_GL","egl")
import eval_dynamic_libero_style as legacy
from realtime_eval.runner import build_parser
from realtime_eval.runtime import RealtimeEpisode
from controlled import HTTPPolicy,ControlledController
from protocol import plan,summary
from journal import load_results


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()




class Episode(RealtimeEpisode):
    def _setup_world(self,env,init_state):
        result=super()._setup_world(env,init_state)
        if result[2]!=10 or result[3]!=40:raise ValueError(f"Exact benchmark requires warmup10/dynamic40, got {result[2:4]}")
        parts=[np.asarray(env.sim.get_state().flatten(),np.float64).tobytes(),
               np.asarray(env.sim.data.mocap_pos).tobytes(),np.asarray(env.sim.data.mocap_quat).tobytes()]
        self.initial_state_sha256=hashlib.sha256(b''.join(parts)).hexdigest()
        return result
    def _build_controller(self,policy,language):
        return ControlledController(self.args.http_policy,language,self.args.comparison_mode,self.args.execution,
                                    self.args.episode_id)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--policy-url',default='http://127.0.0.1:20975');p.add_argument('--pilot',action='store_true')
    p.add_argument('--plan-only',action='store_true');p.add_argument('--resume',action='store_true')
    p.add_argument('--max-steps',type=int,default=600)
    p.add_argument('--cell-index',type=int,help='Formal cell 0..161; one mode/E/speed/level/seed, 50 episodes')
    a=p.parse_args();root=Path(__file__).resolve().parents[2]
    rows=plan(a.pilot);source=root/'libero/libero/dynamic_configs'
    if a.cell_index is not None:
        if a.pilot or not 0<=a.cell_index<162:raise ValueError('cell-index only supports formal cells 0..161')
        rows=rows[a.cell_index*50:(a.cell_index+1)*50]
    identity={'protocol':'fixed_d2_native20hz_v1','pilot':a.pilot,'max_steps':a.max_steps,'plan':rows,
              'native_configs':{p.name:digest(p) for p in sorted(source.glob('libero_dynamic_l*.yaml'))}}
    identity['evaluation_code_sha256']={name:digest(root/'scripts/pi05'/name) for name in
        ('evaluate.py','controlled.py','policy_server.py','rtc.py','protocol.py','journal.py')}
    plan_file=a.output/'plan.json'
    if plan_file.exists():
        if json.loads(plan_file.read_text())!=identity:raise ValueError('Frozen plan changed')
    else:
        a.output.mkdir(parents=True,exist_ok=True);plan_file.write_text(json.dumps(identity,indent=2))
    if a.plan_only:print(json.dumps({'episodes':len(rows),'manifest':str(plan_file)}));return
    policy=HTTPPolicy(a.policy_url)
    identity={**identity,'checkpoint_id':policy.metadata['checkpoint_id'],'training_step':policy.metadata['training_step']}
    manifest=a.output/'comparison.json'
    if manifest.exists():
        if not a.resume or json.loads(manifest.read_text())!=identity:raise ValueError('Output exists or resume identity changed')
    else:manifest.write_text(json.dumps(identity,indent=2))
    results_file=a.output/'results.jsonl'
    results=load_results(results_file,resume=a.resume)
    completed={(r['pair'],r['mode'],r['execution']) for r in results};paired={r['pair']:r['initial_state_sha256'] for r in results}
    for row in rows:
        key=(row['pair'],row['mode'],row['execution'])
        if key in completed:continue
        name=f"{row['pair']}_{row['mode']}_e{row['execution']}";out=a.output/'episodes'/name
        args=build_parser().parse_args(['--output-dir',str(out),'--empty-action','zero','--stop-on-success',
            '--no-save-review-video','--video-fps','20','--max-steps',str(a.max_steps),
            '--latency-source','fixed','--calibrated-latency-seconds','0.1'])
        legacy.apply_reviewed_old_physics_profile(args)
        args.seed=0;args.init_state_id=0;args.replan_steps=10;args.control_mode='sync_hold'
        args.http_policy=policy;args.comparison_mode=row['mode'];args.execution=row['execution'];args.episode_id=row['episode_id']
        # Patch a derived copy only, preserving all original native trajectory/phase fields.
        config_dir=a.output/'speed_configs'/str(row['speed']);config_dir.mkdir(parents=True,exist_ok=True)
        def patch(value):
            if isinstance(value,dict):
                for k,v in value.items():
                    if k=='alpha_mps':value[k]=row['speed']
                    else:patch(v)
            elif isinstance(value,list):
                for v in value:patch(v)
        src=source/f"libero_dynamic_{row['level']}.yaml";derived=config_dir/src.name
        doc=yaml.safe_load(src.read_text());patch(doc)
        text=yaml.safe_dump(doc,sort_keys=False)
        if derived.exists() and derived.read_text()!=text:raise ValueError('Derived config mutated')
        derived.write_text(text)
        paths=legacy.write_effective_config_files(config_dir,out,[row['level']],args)
        items=legacy.build_items(config_dir,[row['level']],[row['trajectory']],keep_static_support_contact=True,
                                static_support_clearance_m=.001,config_path_by_level=paths)
        items=[i for i in items if i['suite']=='libero_spatial' and i['task_id']==0]
        if len(items)!=1:raise ValueError(f'Expected one task: {len(items)}')
        item=copy.deepcopy(items[0]);item['item_id']=name
        random.seed(0);np.random.seed(0)
        episode=Episode(item,args);result=episode.run()
        result.update(row,environment_seed=0,protocol='fixed_d2_native20hz_v1',checkpoint_id=policy.metadata['checkpoint_id'],
                      initial_state_sha256=getattr(episode,'initial_state_sha256',None))
        result['world_contract']='20 Hz native physics; d2 explicit world-advancing control ticks; sync holds robot; async uses previous tail; RTC conditions committed tail. Wall inference is excluded from simulated time.'
        result['policy']='pi05_http';result['policy_server_metadata']=policy.metadata
        result['control_mode']=row['mode'];result['policy_endpoint']=a.policy_url
        result['comparison_delay_steps']=2;result['comparison_delay_seconds']=.1
        result['robot_hold_seconds']=result['action_runtime']['queue_underflow_steps']/20
        if result['status']!='ok':raise RuntimeError(result.get('error_traceback') or result.get('error'))
        state_hash=result['initial_state_sha256']
        if row['pair'] in paired and paired[row['pair']]!=state_hash:raise ValueError('Paired initial state mismatch')
        paired[row['pair']]=state_hash
        trace=[json.loads(line) for line in Path(result['step_trace']).read_text().splitlines()]
        successes=[t for t in trace if t['success']]
        result['first_success_step']=successes[0]['step_idx']+1 if successes else None
        result['first_success_seconds']=result['first_success_step']/20 if successes else None
        assert bool(successes)==result['success']
        Path(result['manifest']).write_text(json.dumps(result,indent=2))
        with results_file.open('a') as stream:stream.write(json.dumps(result)+'\n')
        results.append(result)
        (a.output/'summary.json').write_text(json.dumps(summary(results),indent=2))
        with (a.output/'results.csv').open('w') as stream:
            keys=['pair','mode','execution','seed','speed','level','trajectory','success','first_success_step','first_success_seconds','steps','status','checkpoint_id']
            writer=csv.DictWriter(stream,fieldnames=keys,extrasaction='ignore');writer.writeheader();writer.writerows(results)
        print(json.dumps({k:result[k] for k in ('pair','mode','execution','success','steps')}),flush=True)
    (a.output/'completed.json').write_text(json.dumps({'episodes':len(results),'checkpoint_id':identity['checkpoint_id']}))

if __name__=='__main__':main()
