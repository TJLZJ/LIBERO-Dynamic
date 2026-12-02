"""Immutable training identity checks, independent of accelerator initialization."""
import hashlib
import json
from pathlib import Path
import subprocess

IMMUTABLE = ('task','horizon','seed','batch_size','prompt','openpi_commit','full_finetune',
             'ema','compute_dtype','parameter_dtype','learning_rate','warmup_steps','lr_decay_steps',
             'data_fingerprints','training_code_fingerprints','base_params')


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):
            h.update(block)
    return h.hexdigest()


def fingerprints(root,data,task,expected_commit):
    dependency=root/'external/openpi'
    actual=subprocess.check_output(['git','-C',str(dependency),'rev-parse','HEAD'],text=True).strip()
    if actual!=expected_commit:
        raise ValueError(f'OpenPI revision mismatch: {actual}')
    for args in (['diff','--quiet'],['diff','--cached','--quiet']):
        subprocess.run(['git','-C',str(dependency),*args],check=True)
    return {'data_fingerprints':{name:sha256(data/name) for name in
        ('manifest.json','state.npy','action.npy','episode.npy','episode_end.npy',f'{task}/norm_stats.json')},
        'training_code_fingerprints':{name:sha256(root/'scripts/pi05'/name) for name in
                                     ('train.py','libero_config.py','provenance.py','checkpoint_manifest.py')}}


def validate_resume(previous,current):
    changed=[key for key in IMMUTABLE if key not in previous or previous[key]!=current[key]]
    if changed:
        raise ValueError(f'Resume identity changed or is unversioned: {changed}; use a new run directory')
    if current['requested_steps'] < previous['requested_steps']:
        raise ValueError('Resume target cannot shorten the previous requested run')


def begin_run(run,metadata,resume):
    previous=run/'run.json'
    if resume:
        validate_resume(json.loads(previous.read_text()),metadata)
    # A prior target's completion is evidence, but never the current target's marker.
    completed=run/'completed.json'
    if completed.exists():
        old=json.loads(completed.read_text())
        if old['steps'] < metadata['requested_steps']:
            completed.replace(run/f'completed-step-{old["steps"]}.json')
