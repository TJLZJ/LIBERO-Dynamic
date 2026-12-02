"""Pure experiment matrix and metric definitions; no simulator imports."""
import math
import numpy as np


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

