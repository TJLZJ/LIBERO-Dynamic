"""Full-parameter JAX/FSDP training with episode-held-out validation and resume.

Uses the pinned OpenPI initialization/optimizer implementation. No source or
site-packages in the dependency checkout is patched.
"""
import argparse
import dataclasses
import functools
import importlib.util
import json
import logging
import math
import os
from pathlib import Path
import shutil
import time

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from openpi import transforms
from openpi.models import model as model_api
from openpi.training import checkpoints, sharding
from libero_config import OPENPI_COMMIT, TASKS, LiberoDataset, make_config
from provenance import fingerprints, begin_run
from checkpoint_manifest import publish


def parameter_group(path):
    path = jax.tree_util.keystr(path)
    if "img" in path:
        return "vision"
    if "llm" in path:
        return "action_expert" if "_1" in path else "language"
    return "action_projections"


def group_norms(tree):
    groups = {}
    for path, value in jax.tree_util.tree_flatten_with_path(tree)[0]:
        key = parameter_group(path)
        groups[key] = groups.get(key, 0.) + jnp.sum(jnp.square(value.astype(jnp.float32)))
    return {k: jnp.sqrt(v) for k, v in groups.items()}


def train_step(config, rng, state, batch):
    model = nnx.merge(state.model_def, state.params)
    model.train()
    def loss_fn(m, obs, acts):
        return m.compute_loss(jax.random.fold_in(rng, state.step), obs, acts, train=True).mean()
    loss, grads = nnx.value_and_grad(loss_fn, argnums=nnx.DiffState(0, config.trainable_filter))(model, *batch)
    params = state.params.filter(config.trainable_filter)
    updates, optimizer_state = state.tx.update(grads, state.opt_state, params)
    new_params = optax.apply_updates(params, updates)
    nnx.update(model, new_params)
    result = dataclasses.replace(state, step=state.step+1, params=nnx.state(model), opt_state=optimizer_state)
    info = {"loss": loss, "grad_norm": optax.global_norm(grads)}
    info.update({f"gradient/{k}": v for k,v in group_norms(grads.to_pure_dict()).items()})
    info.update({f"update/{k}": v for k,v in group_norms(updates.to_pure_dict()).items()})
    return result, info


def validation_step(rng, state, batch):
    model = nnx.merge(state.model_def, state.params)
    model.eval()
    loss = model.compute_loss(rng, *batch, train=False)
    return loss.mean(axis=tuple(range(1, loss.ndim)))


class Batches:
    def __init__(self, dataset, config, data_sharding):
        self.dataset, self.config, self.sharding = dataset, config, data_sharding
        self.dc = config.data.create(config.assets_dirs, config.model)
        self.transform = transforms.compose([*self.dc.data_transforms.inputs,
            transforms.Normalize(self.dc.norm_stats, use_quantiles=True), *self.dc.model_transforms.inputs])

    def data_config(self):
        return self.dc

    def batch(self, indices):
        items = [self.transform(self.dataset[int(i)]) for i in indices]
        data = jax.tree.map(lambda *xs: np.stack(xs), *items)
        data = jax.tree.map(lambda x: jax.make_array_from_process_local_data(self.sharding, x), data)
        return model_api.Observation.from_dict(data), data["actions"]

    def at_step(self, step):
        # A pure function of optimizer step makes resumed sample order identical.
        batch = self.config.batch_size
        per_epoch = len(self.dataset)//batch
        epoch, slot = divmod(step, per_epoch)
        indices = np.random.default_rng(self.config.seed+epoch).permutation(len(self.dataset))
        return self.batch(indices[slot*batch:(slot+1)*batch])


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--horizon", type=int, choices=(10,30,50), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base-params", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--fsdp-devices", type=int, default=2)
    parser.add_argument("--validate-every", type=int, default=1000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    cfg = make_config(args.task,args.horizon,args.data,args.base_params,args.output,args.steps,args.batch_size,args.fsdp_devices,args.resume)
    assert jax.device_count() == args.fsdp_devices
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("openpi_train_reference",root/"external/openpi/scripts/train.py")
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    mesh = sharding.make_mesh(cfg.fsdp_devices)
    batch_sharding = jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec())
    run = cfg.checkpoint_dir
    metadata = {"task":args.task,"horizon":args.horizon,"seed":42,"batch_size":args.batch_size,
        "prompt":json.loads((args.data/"manifest.json").read_text())["tasks"][args.task]["prompt"],
        "fsdp_devices":args.fsdp_devices,"openpi_commit":OPENPI_COMMIT,"source_manifest":str(args.data/"manifest.json"),
        "data":str(args.data),"base_params":str(args.base_params),"full_finetune":True,"ema":None,
        "compute_dtype":"bfloat16","parameter_dtype":"float32","learning_rate":2.5e-5,
        "warmup_steps":1000,"lr_decay_steps":30000,"requested_steps":args.steps,
        **fingerprints(root,args.data,args.task,OPENPI_COMMIT)}
    # Validate identity before touching the old metadata or opening a checkpoint manager.
    if args.resume:
        begin_run(run,metadata,True)
    manager, resuming = checkpoints.initialize_checkpoint_dir(cfg.checkpoint_dir,keep_period=None,
        overwrite=False,resume=args.resume,save_full_state=True)
    atomic_json(run/"run.json",metadata)
    train = Batches(LiberoDataset(args.data,args.task,args.horizon,"train"),cfg,batch_sharding)
    val = Batches(LiberoDataset(args.data,args.task,args.horizon,"val"),cfg,batch_sharding)
    rng, init_rng = jax.random.split(jax.random.key(cfg.seed))
    state, state_sharding = reference.init_train_state(cfg,init_rng,mesh,resume=resuming)
    if resuming:
        state = checkpoints.restore_state(manager,state,train)
    jax.block_until_ready(state)
    params = state.params.filter(nnx.Param)
    trainable = state.params.filter(cfg.trainable_filter)
    n_all = sum(x.size for x in jax.tree.leaves(params))
    n_train = sum(x.size for x in jax.tree.leaves(trainable))
    assert n_all == n_train and n_train > 3_000_000_000
    atomic_json(run/"parameter_audit.json",{"total_parameters":n_all,"trainable_parameters":n_train,
        "all_trainable":True,"groups":{g:sum(x.size for p,x in jax.tree_util.tree_flatten_with_path(params.to_pure_dict())[0] if parameter_group(p)==g)
            for g in ("vision","language","action_expert","action_projections")}})
    update = jax.jit(functools.partial(train_step,cfg),in_shardings=(replicated,state_sharding,batch_sharding),
        out_shardings=(state_sharding,replicated),donate_argnums=(1,))
    validate = jax.jit(validation_step,in_shardings=(replicated,state_sharding,batch_sharding),out_shardings=replicated)
    best_file = run/"best.json"
    best = json.loads(best_file.read_text()) if best_file.exists() else {"val_loss":float("inf")}
    metrics = (run/"metrics.jsonl").open("a",buffering=1)
    start = int(state.step)
    for step in range(start,args.steps):
        before = time.perf_counter()
        batch = train.at_step(step)
        with sharding.set_mesh(mesh):
            state, info = update(rng,state,batch)
        info = {k:float(v) for k,v in jax.device_get(info).items()}
        assert all(math.isfinite(v) for v in info.values()), info
        info.update(step=step+1,step_wall_s=time.perf_counter()-before)
        if step == start:
            assert all(info[f"gradient/{g}"] > 0 and info[f"update/{g}"] > 0
                       for g in ("vision","language","action_expert","action_projections")), info
            atomic_json(run/f"gradient_audit_step{step+1}.json",info)
        if (step+1)%10 == 0 or step == start:
            print(json.dumps(info),flush=True)
            metrics.write(json.dumps(info)+"\n")
        if (step+1)%args.validate_every == 0 or step+1 == args.steps:
            total, count = 0., 0
            for offset in range(0,len(val.dataset),cfg.batch_size):
                ids = np.arange(offset,min(offset+cfg.batch_size,len(val.dataset)))
                valid_count = len(ids)
                padded = np.pad(ids,(0,cfg.batch_size-valid_count),mode="edge")
                with sharding.set_mesh(mesh):
                    losses = validate(jax.random.fold_in(jax.random.key(2026),offset),state,val.batch(padded))
                total += float(np.asarray(losses)[:valid_count].sum())
                count += valid_count
            val_loss = total/count
            assert math.isfinite(val_loss)
            checkpoints.save_state(manager,state,train,cfg,step+1,save_full_state=True)
            manager.wait_until_finished()
            event = {"step":step+1,"val_loss":val_loss,"val_frames":count,"checkpoint":str(run/str(step+1))}
            metrics.write(json.dumps(event)+"\n"); print(json.dumps(event),flush=True)
            if val_loss < best["val_loss"]:
                target = run/f"best-step-{step+1}"
                target.mkdir()
                # Hardlinks preserve selected params after the last-state manager rotates.
                for sub in ("params","assets","metadata"):
                    shutil.copytree(run/str(step+1)/sub,target/sub,copy_function=os.link)
                shutil.copy2(run/"run.json",target/"run.json")
                publish(target,step+1)
                previous = best.get("checkpoint")
                best = {**event,"checkpoint":str(target)}
                atomic_json(best_file,best)
                if previous and Path(previous).parent == run and Path(previous).name.startswith("best-step-") and not (Path(previous)/'.exporting').exists():
                    shutil.rmtree(previous)
    manager.wait_until_finished()
    atomic_json(run/"completed.json",{"steps":int(state.step),"best":best})
    print("TRAINING_COMPLETE",json.dumps(best),flush=True)


if __name__ == "__main__":
    main()
