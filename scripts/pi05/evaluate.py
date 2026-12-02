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


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plan(pilot=False):
    rows=[]
    seeds=[10000] if pilot else [10000,20000,30000]
    for seed in seeds:
        for speed in (.03,.06,.09):
            for level in ('l1','l2','l3'):
                # Every native trajectory appears exactly ten times in each
                # formal condition. Repetitions differ only by paired policy RNG.
                trajectories=np.random.default_rng(seed).permutation(np.tile(np.arange(5),10))
                for repeat,trajectory in enumerate(trajectories):
                    pair=f's{int(speed*100):02d}_{level}_seed{seed}_rep{repeat:02d}'
                    episode=seed*10000+int(speed*100)*1000+int(level[1])*100+repeat
                    rows.append(dict(pair=pair,seed=seed,episode_id=episode,speed=speed,level=level,
                                     trajectory=int(trajectory),init_state_id=0,pre_policy_dynamic_steps=40))
    if pilot:
        # Twenty representative paired rollouts spanning all 9 conditions.
        rows=[rows[(i%9)*50+i//9] for i in range(20)]
    return [{**r,'mode':mode,'execution':execution} for execution in ([3] if pilot else [3,10])
            for mode in ('sync','async','rtc') for r in rows]


def summary(results):
    cells={}
    for r in results:
        key=f"{r['mode']}_e{r['execution']}_s{r['speed']}_{r['level']}_seed{r['seed']}"
        cells.setdefault(key,[]).append(r)
    out={}
    for key,rows in cells.items():
        valid=[r for r in rows if r['status']=='ok'];n=len(valid);success=[r for r in valid if r['success']];s=len(success)
        p=s/n if n else None;z=1.95996398454
        if n:
            center=(p+z*z/(2*n))/(1+z*z/n);half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
            interval=[center-half,center+half]
        else:interval=None
        out[key]={'attempts':len(rows),'valid':n,'errors':len(rows)-n,'successes':s,'success_rate':p,'wilson95':interval,
            'success_first_steps':[r['first_success_step'] for r in success],
            'success_first_seconds':[r['first_success_seconds'] for r in success],
            'success_mean_seconds':float(np.mean([r['first_success_seconds'] for r in success])) if s else None,
            'failure_timeouts':[{'steps':r['steps'],'seconds':r['policy_rollout_sim_time_s']} for r in valid if not r['success']],
            'qa_pass':sum(bool(r.get('diagnostics',{}).get('ok')) for r in valid)}
    return out


class Episode(RealtimeEpisode):
    def _setup_world(self,env,init_state):
        result=super()._setup_world(env,init_state)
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
    a=p.parse_args();root=Path(__file__).resolve().parents[2]
    rows=plan(a.pilot);source=root/'libero/libero/dynamic_configs'
    identity={'protocol':'fixed_d2_native20hz_v1','pilot':a.pilot,'max_steps':a.max_steps,'plan':rows,
              'native_configs':{p.name:digest(p) for p in sorted(source.glob('libero_dynamic_l*.yaml'))}}
    if not a.plan_only:
        policy=HTTPPolicy(a.policy_url);identity['checkpoint_id']=policy.metadata['checkpoint_id']
        identity['training_step']=policy.metadata['training_step']
    manifest=a.output/'comparison.json'
    if manifest.exists():
        if not a.resume or json.loads(manifest.read_text())!=identity:raise ValueError('Output exists or resume identity changed')
    else:a.output.mkdir(parents=True,exist_ok=True);manifest.write_text(json.dumps(identity,indent=2))
    if a.plan_only:print(json.dumps({'episodes':len(rows),'manifest':str(manifest)}));return
    results_file=a.output/'results.jsonl'
    results=[json.loads(line) for line in results_file.read_text().splitlines()] if results_file.exists() else []
    completed={(r['pair'],r['mode'],r['execution']) for r in results};paired={r['pair']:r['initial_state_sha256'] for r in results}
    for row in rows:
        key=(row['pair'],row['mode'],row['execution'])
        if key in completed:continue
        name=f"{row['pair']}_{row['mode']}_e{row['execution']}";out=a.output/'episodes'/name
        args=build_parser().parse_args(['--output-dir',str(out),'--empty-action','zero','--stop-on-success',
            '--no-save-review-video','--video-fps','20','--max-steps',str(a.max_steps),
            '--latency-source','fixed','--calibrated-latency-seconds','0.1'])
        legacy.apply_reviewed_old_physics_profile(args)
        args.seed=row['seed'];args.init_state_id=0;args.replan_steps=10;args.control_mode='sync_hold'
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
        episode=Episode(item,args);result=episode.run()
        result.update(row,protocol='fixed_d2_native20hz_v1',checkpoint_id=policy.metadata['checkpoint_id'],
                      initial_state_sha256=getattr(episode,'initial_state_sha256',None))
        result['world_contract']='20 Hz native physics; d2 explicit world-advancing control ticks; sync holds robot; async uses previous tail; RTC conditions committed tail. Wall inference is excluded from simulated time.'
        result['policy']='pi05_http';result['policy_server_metadata']=policy.metadata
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
