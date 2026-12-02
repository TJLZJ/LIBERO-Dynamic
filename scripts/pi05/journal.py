"""Recover only an interrupted final JSONL write; middle corruption fails closed."""
import json
from pathlib import Path
import time


def load_results(path,resume=False):
    path=Path(path)
    if not path.exists():return []
    raw=path.read_bytes();lines=raw.splitlines(keepends=True);records=[]
    for index,line in enumerate(lines):
        try:records.append(json.loads(line))
        except (json.JSONDecodeError,UnicodeDecodeError):
            if not resume or index!=len(lines)-1 or line.endswith(b'\n'):raise
            backup=path.with_name(path.name+f'.interrupted-tail-{time.time_ns()}')
            backup.write_bytes(line)
            temporary=path.with_name(path.name+'.repair.tmp')
            temporary.write_bytes(b''.join(lines[:index]));temporary.replace(path)
            return records
    if raw and not raw.endswith(b'\n'):
        if not resume:raise ValueError('Journal has no final newline; use explicit resume')
        with path.open('ab') as stream:stream.write(b'\n')
    return records
