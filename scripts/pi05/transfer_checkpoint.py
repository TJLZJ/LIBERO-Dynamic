"""Resumable byte-exact checkpoint transfer through the local SSH client.

No credentials are forwarded or copied. Each 64 MiB block travels over two
ordinary authenticated SSH connections. A final full-file SHA audit precedes
atomic publication; all original FP32 bytes and checkpoint identity survive.
"""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import re
import threading
from pathlib import Path,PurePosixPath
import shlex
import signal
import subprocess
import time


def command(host,code,*args):
    return ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15',host,
            'python3 -c '+shlex.quote(code)+' '+shlex.join(map(str,args))]


def remote(host,code,*args,timeout=600):
    process=subprocess.Popen(command(host,code,*args),text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
    try:
        out,err=process.communicate(timeout=timeout)
        if process.returncode:raise RuntimeError(err)
        return out.strip()
    finally:
        stop(process)
        process.stdout.close();process.stderr.close()


def stop(process):
    # The session/group was created by this process, never the user's shell.
    try:os.killpg(process.pid,signal.SIGTERM)
    except ProcessLookupError:pass
    try:process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:os.killpg(process.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        process.wait()
    try:os.killpg(process.pid,signal.SIGKILL)
    except ProcessLookupError:pass


def main():
    p=argparse.ArgumentParser();p.add_argument('--source-host',default='wuwen-2');p.add_argument('--source',required=True)
    p.add_argument('--target-host',default='4090-40ka');p.add_argument('--destination-root',required=True)
    p.add_argument('--checkpoint-id',required=True);p.add_argument('--workers',type=int,default=8);p.add_argument('--state',type=Path,required=True)
    a=p.parse_args();assert 1<=a.workers<=8
    for host in (a.source_host,a.target_host):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',host):raise ValueError('Use an existing SSH host alias')
    for name in (a.source,a.destination_root):
        path=PurePosixPath(name)
        if not path.is_absolute() or '..' in path.parts:raise ValueError('Expected safe absolute remote paths')
    def interrupted(signum,_frame):raise KeyboardInterrupt(f"Signal {signum}")
    signal.signal(signal.SIGTERM,interrupted)
    a.state.parent.mkdir(parents=True,exist_ok=True)
    lock=a.state.with_suffix('.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=json.loads(remote(a.source_host,'import pathlib,sys;print((pathlib.Path(sys.argv[1])/"checkpoint-manifest.json").read_text())',a.source))
    cid=manifest['checkpoint_id']
    if cid!=a.checkpoint_id:raise ValueError('Unexpected source checkpoint identity')
    payload={k:v for k,v in manifest.items() if k!='checkpoint_id'}
    assert len(cid)==64 and hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()==cid
    files=dict(manifest['files'])
    # Transfer the manifest's actual bytes as well; its content identity is already checked above.
    actual=remote(a.source_host,'import pathlib,hashlib,json,sys;p=pathlib.Path(sys.argv[1])/"checkpoint-manifest.json";b=p.read_bytes();print(json.dumps({"bytes":len(b),"sha256":hashlib.sha256(b).hexdigest()}))',a.source)
    files['checkpoint-manifest.json']=json.loads(actual)
    for name,item in files.items():
        path=PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or str(path)!=name or not name or item['bytes']<0:raise ValueError('Unsafe manifest path/size')
    dest=str(PurePosixPath(a.destination_root)/cid);stage=str(PurePosixPath(a.destination_root)/('.'+cid+'.incoming'))
    contract={'checkpoint_id':cid,'source':a.source,'files':files,'chunk_bytes':64*2**20}
    done=json.loads(remote(a.target_host,'''import json,sys
from pathlib import Path
root=Path(sys.argv[1]);contract=json.loads(sys.argv[2]);root.mkdir(parents=True,exist_ok=True)
p=root/'transfer.json'
if p.exists():assert json.loads(p.read_text())==contract,'Transfer contract changed'
else:p.write_text(json.dumps(contract,indent=2))
(root/'parts').mkdir(exist_ok=True)
import hashlib
done={}
for part in (root/'parts').glob('*.part'):
 checksum=part.with_suffix('.sha256')
 if not checksum.exists():continue
 h=hashlib.sha256()
 with part.open('rb') as f:
  for block in iter(lambda:f.read(2**20),b''):h.update(block)
 if h.hexdigest()==checksum.read_text().strip():done[part.name]=part.stat().st_size
print(json.dumps(done))
''',stage,json.dumps(contract)))
    tasks=[];block=contract['chunk_bytes'];ordered=sorted(files)
    for index,name in enumerate(ordered):
        size=files[name]['bytes']
        for chunk,offset in enumerate(range(0,size,block)):
            count=min(block,size-offset);key=f'f{index:05d}-c{chunk:05d}.part'
            if done.get(key)!=count:tasks.append((name,offset,count,key))
    print(json.dumps({'checkpoint_id':cid,'total_bytes':sum(x['bytes'] for x in files.values()),'remaining_chunks':len(tasks),'workers':a.workers}),flush=True)
    started=time.monotonic();completed=0
    cancelled=threading.Event();active=set();active_lock=threading.Lock()
    def transfer(task):
        name,offset,count,key=task
        src_code='''import sys,hashlib
with open(sys.argv[1],'rb') as f:
 f.seek(int(sys.argv[2]));count=int(sys.argv[3]);data=f.read(count)
 if len(data)!=count:raise EOFError('Source shortened')
 sys.stdout.buffer.write(hashlib.sha256(data).hexdigest().encode()+b'\\n')
 sys.stdout.buffer.write(data)
'''
        dst_code='''import sys,os,hashlib,re
from pathlib import Path
p=Path(sys.argv[1]);count=int(sys.argv[2]);temporary=p.with_suffix('.partial')
expected=sys.stdin.buffer.readline(66).strip().decode('ascii')
assert re.fullmatch('[0-9a-f]{64}',expected),'Missing source block SHA'
h=hashlib.sha256()
with temporary.open('wb') as f:
 left=count
 while left:
  b=sys.stdin.buffer.read(min(left,2**20))
  if not b:raise EOFError('Truncated transfer')
  f.write(b);h.update(b);left-=len(b)
 if sys.stdin.buffer.read(1):raise ValueError('Oversized transfer')
 f.flush();os.fsync(f.fileno())
assert h.hexdigest()==expected,'Block SHA mismatch'
temporary.replace(p);p.with_suffix('.sha256').write_text(expected+'\\n')
'''
        errors=[]
        for attempt in range(3):
            if cancelled.is_set():raise RuntimeError("Transfer cancelled")
            source=target=None
            try:
                # Cancellation and process registration share this lock, so a
                # newly spawned SSH cannot escape the main thread's cleanup.
                with active_lock:
                    if cancelled.is_set():raise RuntimeError("Transfer cancelled")
                    source=subprocess.Popen(command(a.source_host,src_code,str(PurePosixPath(a.source)/name),offset,count),stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
                    active.add(source)
                    target=subprocess.Popen(command(a.target_host,dst_code,stage+'/parts/'+key,count),stdin=source.stdout,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,start_new_session=True)
                    active.add(target)
                source.stdout.close()
                _,err=target.communicate(timeout=600);source.wait(timeout=30)
                if target.returncode or source.returncode:raise RuntimeError((err.decode(errors='replace'),source.stderr.read().decode(errors='replace')))
                return count
            except Exception as exc:errors.append(str(exc))
            finally:
                for process in (source,target):
                    if process is not None:
                        stop(process)
                        with active_lock:active.discard(process)
                        for stream in (process.stdin,process.stdout,process.stderr):
                            if stream is not None and not stream.closed:stream.close()
            time.sleep(1)
        raise RuntimeError({'chunk':key,'errors':errors})
    pool=concurrent.futures.ThreadPoolExecutor(a.workers)
    futures=[]
    try:
        for task in tasks:futures.append(pool.submit(transfer,task))
        for future in concurrent.futures.as_completed(futures):
            completed+=future.result()
            print(json.dumps({'transferred_bytes':completed,'seconds':round(time.monotonic()-started,2)}),flush=True)
    except BaseException:
        cancelled.set()
        with active_lock:processes=list(active)
        for process in processes:stop(process)
        for future in futures:future.cancel()
        raise
    finally:pool.shutdown(wait=True,cancel_futures=True)
    result=remote(a.target_host,'''import fcntl,hashlib,json,sys
from pathlib import Path
stage,dest=map(Path,sys.argv[1:3]);contract=json.loads((stage/'transfer.json').read_text())
# SSH disconnect does not guarantee remote process exit. Serialize the entire
# assembly/publication phase even when an old finalizer is still running.
lock=(stage/'finalize.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
out=stage/'checkpoint';out.mkdir(exist_ok=True)
for index,(name,item) in enumerate(sorted(contract['files'].items())):
 p=out/name;p.parent.mkdir(parents=True,exist_ok=True);h=hashlib.sha256();size=0
 with p.open('wb') as writer:
  for chunk,offset in enumerate(range(0,item['bytes'],contract['chunk_bytes'])):
   part=stage/'parts'/f'f{index:05d}-c{chunk:05d}.part'
   with part.open('rb') as reader:
    for block in iter(lambda:reader.read(2**20),b''):writer.write(block);h.update(block);size+=len(block)
 assert size==item['bytes'] and h.hexdigest()==item['sha256'],f'Integrity failure: {name}'
if dest.exists():
 for name,item in contract['files'].items():
  h=hashlib.sha256()
  with (dest/name).open('rb') as f:
   for b in iter(lambda:f.read(2**20),b''):h.update(b)
  assert h.hexdigest()==item['sha256']
else:out.rename(dest)
print(json.dumps({'destination':str(dest),'checkpoint_id':contract['checkpoint_id'],'files_verified':len(contract['files'])}))
''',stage,dest,timeout=3600)
    a.state.write_text(result+'\n');print(result,flush=True)

if __name__=='__main__':main()
