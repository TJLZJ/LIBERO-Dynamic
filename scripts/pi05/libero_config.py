"""Pinned OpenPI adapter for released LIBERO-Dynamic delta-pose demonstrations."""
import dataclasses
import json
from pathlib import Path
import numpy as np
from openpi import transforms
from openpi.models.pi0_config import Pi0Config
from openpi.policies.libero_policy import LiberoInputs, LiberoOutputs
from openpi.shared import normalize
from openpi.training import config, optimizer, weight_loaders

OPENPI_COMMIT = 'd711565315886bb571dfcb12a1288a99cfee1857'
SUITES = ('libero_spatial','libero_object','libero_goal','libero_10')
TASKS = tuple(f'{suite}_task{i:02d}' for suite in SUITES for i in range(10))


@dataclasses.dataclass(frozen=True)
class LiberoDataConfig(config.DataConfigFactory):
    repo_id: str | None = None
    cache_root: str = ''
    task: str = 'libero_spatial_task00'

    def create(self, assets_dirs, model_config):
        stats = normalize.load(Path(self.cache_root)/self.task) if self.cache_root else None
        return config.DataConfig(asset_id=self.task,norm_stats=stats,use_quantile_norm=True,
            data_transforms=transforms.Group(
                inputs=[LiberoInputs(model_type=model_config.model_type)],outputs=[LiberoOutputs()]),
            model_transforms=config.ModelTransformFactory()(model_config))


def make_config(task,horizon,cache_root='',base_params='',output='',steps=10000,batch=32,fsdp=1,resume=False):
    if task not in TASKS or horizon not in (10,30,50):raise ValueError((task,horizon))
    return config.TrainConfig(name=f'pi05_libero_dynamic_{task}_h{horizon}',exp_name='seed42',
        model=Pi0Config(pi05=True,action_horizon=horizon),
        data=LiberoDataConfig(cache_root=str(cache_root),task=task),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(base_params)),
        batch_size=batch,fsdp_devices=fsdp,num_workers=0,num_train_steps=steps,
        checkpoint_base_dir=str(output),
        lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=1000,peak_lr=2.5e-5,
            decay_steps=30000,decay_lr=2.5e-6),optimizer=optimizer.AdamW(clip_gradient_norm=1.),
        ema_decay=None,seed=42,save_full_state=True,keep_period=None,resume=resume,wandb_enabled=False,valid=True)


class LiberoDataset:
    def __init__(self,root,task,horizon,split):
        self.root,self.task,self.horizon=Path(root),task,horizon
        manifest=json.loads((self.root/'manifest.json').read_text())
        self.arrays={k:np.load(self.root/f'{k}.npy',mmap_mode='r') for k in
                     ('state','action','episode','episode_end','image','wrist_image')}
        self.indices=np.flatnonzero(np.isin(self.arrays['episode'],manifest['tasks'][task][split]))
        self.prompt=manifest['tasks'][task]['prompt']
        if not len(self.indices):raise ValueError('Empty split')

    def __len__(self):return len(self.indices)

    def __getitem__(self,index):
        index=int(self.indices[index])
        future=np.minimum(index+np.arange(self.horizon),self.arrays['episode_end'][index]-1)
        assert np.all(self.arrays['episode'][future]==self.arrays['episode'][index])
        return {'observation/state':self.arrays['state'][index].copy(),
                'observation/image':self.arrays['image'][index],
                'observation/wrist_image':self.arrays['wrist_image'][index],
                'actions':self.arrays['action'][future].copy(),'prompt':self.prompt}
