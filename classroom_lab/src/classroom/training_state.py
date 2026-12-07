"""Atomic committed progress. Native games are never resumed mid-episode."""
import hashlib
import json
import os
import random
from pathlib import Path
import numpy as np
import torch


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path=Path(path);temp=path.with_name(path.name+'.tmp')
    with temp.open('w') as stream:
        json.dump(value,stream,indent=2);stream.flush();os.fsync(stream.fileno())
    os.replace(str(temp),str(path))


def checkpoint(path,model,optimizer,config,progress,identity):
    path=Path(path);temp=path.with_name(path.name+'.tmp')
    saved={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'config':config,
           'steps':progress['steps'],'progress':progress,'identity':identity,
           'torch_rng':torch.get_rng_state(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate()}
    with temp.open('wb') as stream:
        torch.save(saved,stream);stream.flush();os.fsync(stream.fileno())
    os.replace(str(temp),str(path))


def restore(path,model,optimizer,identity):
    saved=torch.load(str(path),map_location='cpu')
    if saved['identity']!=identity:raise ValueError('Resume source/config/data identity changed')
    model.load_state_dict(saved['model'],strict=True);optimizer.load_state_dict(saved['optimizer'])
    torch.set_rng_state(saved['torch_rng']);np.random.set_state(saved['numpy_rng']);random.setstate(saved['python_rng'])
    return saved['progress']


def optimize_slice(batch,count,gamma,lam):
    """Trim only a final certified cohort, bootstrapping its unused next state."""
    from .ppo import gae
    if not batch['dones'][-1]:raise ValueError('Cohort must end with a certified terminal episode')
    if count<1 or count>len(batch['obs']):raise ValueError('Invalid optimization slice')
    last_value=float(batch['values'][count]) if count<len(batch['obs']) and not batch['dones'][count-1] else 0.
    result={key:values[:count] for key,values in batch.items()}
    result['advantages'],result['returns']=gae(result['rewards'],result['values'],result['dones'],last_value,gamma,lam)
    return result,last_value
