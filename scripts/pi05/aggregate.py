"""Fail-closed aggregation of the 162 formal Slurm cells, including pairing."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np

from protocol import plan,summary


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--partial',action='store_true');a=p.parse_args()
    expected={(r['pair'],r['mode'],r['execution']) for r in plan(False)}
    records=[];seen=set();paired={};checkpoint=None;missing=[];common=None
    for cell in range(162):
        folder=a.root/f'cell-{cell}'/'comparison';result=folder/'results.jsonl'
        if not result.exists():missing.append(cell);continue
        identity=json.loads((folder/'comparison.json').read_text())
        contract={k:identity[k] for k in ('protocol','pilot','max_steps','native_configs','evaluation_code_sha256','checkpoint_id','training_step')}
        if common is None:common=contract
        if common!=contract:raise ValueError('Mixed evaluation protocol/code/configuration identities')
        expected_rows=plan(False)[cell*50:(cell+1)*50]
        if identity['plan']!=expected_rows:raise ValueError('Cell plan differs from the frozen full matrix')
        expected_by_key={(r['pair'],r['mode'],r['execution']):r for r in expected_rows}
        if checkpoint is None:checkpoint=identity['checkpoint_id']
        if identity['checkpoint_id']!=checkpoint:raise ValueError('Mixed checkpoint identities')
        rows=[json.loads(line) for line in result.read_text().splitlines()]
        expected_cell={(r['pair'],r['mode'],r['execution']) for r in plan(False)[cell*50:(cell+1)*50]}
        got=set()
        for r in rows:
            key=(r['pair'],r['mode'],r['execution'])
            if key in seen or key not in expected_cell:raise ValueError(f'Duplicate or unexpected record {key}')
            if any(r.get(field)!=value for field,value in expected_by_key[key].items()):raise ValueError('Episode conditions differ from its planned row')
            if r['checkpoint_id']!=checkpoint or r['status']!='ok':raise ValueError('Invalid episode/checkpoint')
            if r.get('environment_seed')!=0 or r['init_state_id']!=0 or r['setup']['pre_policy_dynamic_steps_done']!=40:
                raise ValueError('Native benchmark initialization contract changed')
            h=r['initial_state_sha256']
            if not isinstance(h,str) or len(h)!=64:raise ValueError('Missing initial-state hash')
            if r['pair'] in paired and paired[r['pair']]!=h:raise ValueError(f"Physical state differs for {r['pair']}")
            paired[r['pair']]=h;seen.add(key);got.add(key);records.append(r)
        if got!=expected_cell or not (folder/'completed.json').exists():missing.append(cell)
    complete=seen==expected and not missing
    report={'complete':complete,'episodes':len(records),'expected_episodes':8100,'missing_or_incomplete_cells':missing,
            'checkpoint_id':checkpoint,'protocol_identity':common,'paired_initial_states_verified':len(paired),'cells':summary(records)}
    (a.root/'summary.json').write_text(json.dumps(report,indent=2))
    with (a.root/'results.csv').open('w') as stream:
        fields=['pair','mode','execution','seed','speed','level','trajectory','success','first_success_step','first_success_seconds','steps','status','checkpoint_id']
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(records)
    print(json.dumps({k:v for k,v in report.items() if k!='cells'}))
    if not complete and not a.partial:sys.exit(2)

if __name__=='__main__':main()
