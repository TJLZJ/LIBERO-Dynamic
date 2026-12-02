"""Audit and decode one official dynamic task; never edit or relabel source data."""
import argparse
import hashlib
import json
from pathlib import Path
import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

REVISION='f9948de07267dfea9c59f9644cb8e0329574e51c'
SUITES=('libero_spatial','libero_object','libero_goal','libero_10')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):h.update(block)
    return h.hexdigest()


def prepare(source,output,suite,task_id):
    if output.exists():raise FileExistsError(output)
    root=source/suite
    info=json.loads((root/'meta/info.json').read_text())
    assert info['fps']==20 and info['total_episodes']==450
    prompts={r['task_index']:r['task'] for r in map(json.loads,(root/'meta/tasks.jsonl').read_text().splitlines())}
    episodes=[r for r in map(json.loads,(root/'meta/episodes.jsonl').read_text().splitlines()) if prompts[task_id] in r['tasks']]
    assert len(episodes)==45
    episodes.sort(key=lambda r:r['episode_index'])
    output.mkdir(parents=True)
    n=sum(r['length'] for r in episodes)
    state=np.empty((n,8),np.float32);action=np.empty((n,7),np.float32)
    eid=np.empty(n,np.int64);ends=np.empty(n,np.int64)
    cameras={c:np.lib.format.open_memmap(output/f'{c}.npy',mode='w+',dtype=np.uint8,shape=(n,224,224,3)) for c in ('image','wrist_image')}
    source_files=set(root/'meta'/name for name in ('info.json','tasks.jsonl','episodes.jsonl'))
    offset=0;condition_counts={};source_item_ids=[]
    for ep in episodes:
        i,length=ep['episode_index'],ep['length'];chunk=i//info['chunks_size']
        path=root/info['data_path'].format(episode_chunk=chunk,episode_index=i)
        rows=pq.read_table(path).to_pydict();source_files.add(path)
        assert len(rows['action'])==length
        assert np.array_equal(rows['frame_index'],np.arange(length))
        assert np.all(np.asarray(rows['episode_index'])==i) and np.all(np.asarray(rows['task_index'])==task_id)
        assert np.allclose(rows['timestamp'],np.arange(length)/20,atol=1e-5)
        s,a=np.asarray(rows['observation.state'],np.float32),np.asarray(rows['action'],np.float32)
        assert s.shape==(length,8) and a.shape==(length,7) and np.isfinite(s).all() and np.isfinite(a).all()
        assert set(np.unique(a[:,6])).issubset({-1.,1.})
        state[offset:offset+length]=s;action[offset:offset+length]=a
        eid[offset:offset+length]=i;ends[offset:offset+length]=offset+length
        for camera,array in cameras.items():
            path=root/info['video_path'].format(episode_chunk=chunk,episode_index=i,video_key='observation.images.'+camera)
            source_files.add(path);count=0
            with av.open(str(path)) as container:
                for frame in container.decode(video=0):
                    assert count<length and abs(float(frame.pts*frame.time_base)-count/20)<1e-4
                    rgb=frame.to_ndarray(format='rgb24');assert rgb.shape==(256,256,3)
                    # Released videos already use policy orientation; do not rotate them again.
                    array[offset+count]=np.asarray(Image.fromarray(rgb).resize((224,224),Image.Resampling.BILINEAR))
                    count+=1
            assert count==length,(i,camera,count,length)
        item=rows['source.item_id'][0];source_item_ids.append(item)
        key=(round(float(np.asarray(rows['dynamic.speed_mps'][0]).item()),2),int(np.asarray(rows['dynamic.level'][0]).item()),int(np.asarray(rows['dynamic.trajectory_index'][0]).item()))
        condition_counts[str(key)]=condition_counts.get(str(key),0)+1
        offset+=length
        print(json.dumps({'episode':i,'frames':length,'decoded':offset}),flush=True)
    assert len(set(source_item_ids))==45 and len(condition_counts)==45
    for camera,array in cameras.items():array.flush()
    for key,value in [('state',state),('action',action),('episode',eid),('episode_end',ends)]:np.save(output/f'{key}.npy',value)
    shuffled=np.random.default_rng(42).permutation([r['episode_index'] for r in episodes])
    val,train=sorted(shuffled[:5].tolist()),sorted(shuffled[5:].tolist())
    train_mask=np.isin(eid,train);stats={}
    for key,array in [('state',state),('actions',action)]:
        x=array[train_mask];stats[key]={'mean':x.mean(0).tolist(),'std':x.std(0).tolist(),
            'q01':np.quantile(x,.01,axis=0).tolist(),'q99':np.quantile(x,.99,axis=0).tolist()}
    task=f'{suite}_task{task_id:02d}';(output/task).mkdir()
    (output/task/'norm_stats.json').write_text(json.dumps({'norm_stats':stats},indent=2))
    manifest={'revision':REVISION,'source':str(source),'fps':20,'frames':n,'episodes':45,
        'tasks':{task:{'suite':suite,'task_id':task_id,'prompt':prompts[task_id],'train':train,'val':val}},
        'source_sha256':{str(p.relative_to(source)):digest(p) for p in sorted(source_files)},
        'array_sha256':{p.name:digest(p) for p in sorted(output.glob('*.npy'))},
        'source_item_ids':source_item_ids,'condition_counts':condition_counts,
        'representation':'7D native delta_eef plus gripper -1 open, +1 close; 8D eef_axisangle_gripper_state',
        'normalization':'train_frames_only','split_seed':42,'validation_episodes':5,
        'training_episodes':40,'image_orientation':'released policy-oriented RGB, no additional rotation'}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps({'complete':True,'task':task,'frames':n,'train':40,'val':5}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--suite',choices=SUITES,default='libero_spatial');p.add_argument('--task-id',type=int,default=0)
    a=p.parse_args();prepare(a.source,a.output,a.suite,a.task_id)
