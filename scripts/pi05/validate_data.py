"""CPU-only independent audits of split leakage, normalization and episode tails."""
import argparse
import json
from pathlib import Path
import numpy as np
from libero_config import LiberoDataset

p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
m=json.loads((a.root/'manifest.json').read_text());task='libero_spatial_task00';spec=m['tasks'][task]
assert len(spec['train'])==40 and len(spec['val'])==5 and not set(spec['train'])&set(spec['val'])
train=LiberoDataset(a.root,task,10,'train');val=LiberoDataset(a.root,task,10,'val')
assert len(train)+len(val)==3405
stats=json.loads((a.root/task/'norm_stats.json').read_text())['norm_stats']
for key,source in [('state','state'),('actions','action')]:
    x=train.arrays[source][train.indices]
    for name,expected in [('mean',x.mean(0)),('std',x.std(0)),('q01',np.quantile(x,.01,axis=0)),('q99',np.quantile(x,.99,axis=0))]:
        np.testing.assert_allclose(stats[key][name],expected,rtol=1e-6,atol=1e-7)
for dataset in (train,val):
    for offset,index in enumerate(dataset.indices):
        if index+1==dataset.arrays['episode_end'][index]:
            item=dataset[offset];np.testing.assert_array_equal(item['actions'],np.tile(dataset.arrays['action'][index],(10,1)))
print(json.dumps({'train_episodes':40,'val_episodes':5,'train_frames':len(train),'val_frames':len(val),'normalization':'train-only recomputed','episode_tail_windows':'all checked'}))
