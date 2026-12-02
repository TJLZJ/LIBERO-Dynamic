"""Content identity for an exported checkpoint; verify after every transfer."""
import argparse
import hashlib
import json
from pathlib import Path
from provenance import sha256


def content_id(payload):
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def publish(root,step):
    root=Path(root)
    files={str(p.relative_to(root)):{'sha256':sha256(p),'bytes':p.stat().st_size}
           for parent in ('params','assets') for p in sorted((root/parent).rglob('*')) if p.is_file()}
    files['run.json']={'sha256':sha256(root/'run.json'),'bytes':(root/'run.json').stat().st_size}
    payload={'schema':1,'training_step':step,'files':files}
    manifest={**payload,'checkpoint_id':content_id(payload)}
    temporary=root/'checkpoint-manifest.json.tmp'
    temporary.write_text(json.dumps(manifest,indent=2))
    temporary.replace(root/'checkpoint-manifest.json')
    return manifest


def verify(root,full=True):
    root=Path(root)
    manifest=json.loads((root/'checkpoint-manifest.json').read_text())
    payload={k:v for k,v in manifest.items() if k!='checkpoint_id'}
    if manifest['checkpoint_id']!=content_id(payload):
        raise ValueError('Checkpoint manifest identity mismatch')
    for name,item in manifest['files'].items():
        path=root/name
        if path.stat().st_size!=item['bytes'] or (full and sha256(path)!=item['sha256']):
            raise ValueError(f'Checkpoint content mismatch: {name}')
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('checkpoint',type=Path)
    p.add_argument('--publish-step',type=int)
    a=p.parse_args()
    result=publish(a.checkpoint,a.publish_step) if a.publish_step is not None else verify(a.checkpoint)
    print(json.dumps({'checkpoint_id':result['checkpoint_id'],'training_step':result['training_step'],'files':len(result['files'])}))
