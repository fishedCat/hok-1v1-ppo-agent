"""Weighted BC / DAgger retraining on our own labelled public-SDK data."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / 'src'))
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
from classroom.gongsunli import SCHEMA
from classroom.policy import ActorCritic,evaluate_actions,ACTION_SIZES
from classroom.experiment import save_checkpoint,reload_check
from classroom.provenance import source_snapshot


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',required=True)
    p.add_argument('--data',nargs='+',required=True);p.add_argument('--init-checkpoint')
    p.add_argument('--epochs',type=int,default=70);p.add_argument('--hidden',type=int,default=192)
    p.add_argument('--tactics',action='store_true')
    p.add_argument('--final-policy',action='store_true')
    args=p.parse_args();out=Path(args.run_dir);out.mkdir(parents=True,exist_ok=False);(out/'checkpoints').mkdir()
    schema=SCHEMA
    if args.tactics:
        from classroom.tactics import SCHEMA as schema
    if args.final_policy:
        from classroom.final_policy import SCHEMA as schema
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(42)
    keys=('obs','actions','masks','active');arrays={k:[] for k in keys};sample_weights=[];train=[];validation=[];offset=0;provenance=[]
    for path in args.data:
        path=Path(path);meta=json.loads((path.parent/'metadata.json').read_text())
        if meta.get('schema')!=schema:raise ValueError('Data schema mismatch')
        with np.load(str(path)) as d:
            episodes=np.unique(d['episode_ids']);held=episodes[-max(1,len(episodes)//4):]
            if len(episodes)<2:raise ValueError('Each dataset must have >=2 whole episodes')
            train.extend((offset+np.flatnonzero(~np.isin(d['episode_ids'],held))).tolist())
            validation.extend((offset+np.flatnonzero(np.isin(d['episode_ids'],held))).tolist())
            for k in keys:arrays[k].append(d[k].copy())
            sample_weights.append(d['sample_weights'].copy() if 'sample_weights' in d else np.ones(len(d['obs']),dtype=np.float32))
            offset+=len(d['obs'])
            provenance.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                               'mode':meta['mode'],'held_out_episodes':held.tolist(),'samples':len(d['obs'])})
    tensors={k:torch.as_tensor(np.concatenate(v),dtype=torch.long if k=='actions' else torch.float32) for k,v in arrays.items()}
    train=torch.tensor(train);validation=torch.tensor(validation)
    sample_weights=torch.as_tensor(np.concatenate(sample_weights),dtype=torch.float32)
    config={'obs_dim':tensors['obs'].shape[1],'hidden':args.hidden,'observation_schema':schema,'hero_id':199,'skill_id':80115,
            'learning_rate':.0007,'algorithm':'weighted_behavior_cloning_on_aggregated_teacher_labels','seed':42}
    model=ActorCritic(config['obs_dim'],config['hidden'])
    if args.init_checkpoint:
        saved=torch.load(args.init_checkpoint,map_location='cpu')
        if saved['config']['observation_schema']!=schema:raise ValueError('Initial schema mismatch')
        model.load_state_dict(saved['model'])
    initial={k:v.clone() for k,v in model.state_dict().items()}
    optimizer=torch.optim.Adam(model.parameters(),lr=config['learning_rate'])
    counts=torch.bincount(tensors['actions'][train,0],minlength=12).float()
    weights=torch.sqrt(counts.max()/counts.clamp_min(1)).clamp(1,8)
    weights[counts==0]=1
    metadata={'schema':schema,'datasets':provenance,'training_samples':len(train),'validation_samples':len(validation),
              'split':'Final quarter of whole episodes in EACH source is held out; no random frame split.',
              'button_training_counts':counts.tolist(),'button_loss_weights':weights.tolist(),
              'epochs':args.epochs,'init_checkpoint':args.init_checkpoint,'vendor_pretrained_weights_used':False,
              'source_sha256':{str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in
                               list((ROOT / 'src' / 'classroom').glob('*.py'))+[Path(__file__)]}}
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2));(out/'config.json').write_text(json.dumps(config,indent=2))
    metadata['source_sha256']=source_snapshot(out,__file__)
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    best=float('inf');best_epoch=0
    for epoch in range(args.epochs):
        model.train();losses=[]
        for indices in train[torch.randperm(len(train))].split(512):
            logp,_,_=evaluate_actions(model,**{k:tensors[k][indices] for k in keys})
            w=weights[tensors['actions'][indices,0]]*sample_weights[indices]
            loss=-(logp*w).sum()/w.sum()
            if not torch.isfinite(loss):raise FloatingPointError('Non-finite cloning loss')
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();losses.append(float(loss))
        model.eval();nll=[];ws=[];correct=[];labels=[]
        with torch.no_grad():
            for indices in validation.split(1024):
                logp,_,_=evaluate_actions(model,**{k:tensors[k][indices] for k in keys})
                logits,_=model(tensors['obs'][indices]);button=logits[:,:12].masked_fill(~tensors['masks'][indices,:12].bool(),-1e9).argmax(-1)
                nll.extend((-logp).tolist());ws.extend((weights[tensors['actions'][indices,0]]*sample_weights[indices]).tolist())
                correct.extend((button==tensors['actions'][indices,0]).tolist());labels.extend(tensors['actions'][indices,0].tolist())
        score=float(np.average(nll,weights=ws))
        accuracy={str(b):float(np.asarray(correct)[np.asarray(labels)==b].mean()) for b in sorted(set(labels))}
        row={'epoch':epoch+1,'train_weighted_joint_nll':float(np.mean(losses)),'validation_joint_nll':float(np.mean(nll)),
             'validation_weighted_joint_nll':score,'validation_button_accuracy':float(np.mean(correct)),'per_button_accuracy':accuracy}
        with (out/'updates.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if score<best:
            best=score;best_epoch=epoch+1;save_checkpoint(out/'checkpoints/best.pt',model,optimizer,config,0)
        if epoch%10==0 or epoch==args.epochs-1:print('CLONE',json.dumps(row),flush=True)
    model.load_state_dict(torch.load(str(out/'checkpoints/best.pt'),map_location='cpu')['model'])
    delta=float(torch.sqrt(sum(((v-initial[k])**2).sum() for k,v in model.state_dict().items())))
    if not delta>0:raise AssertionError('Parameters did not change')
    save_checkpoint(out/'checkpoints/final.pt',model,optimizer,config,0)
    _,check=reload_check(out/'checkpoints/final.pt',model,tensors['obs'][0].numpy())
    summary={'completed':True,'best_epoch':best_epoch,'best_validation_weighted_joint_nll':best,
             'parameter_delta_l2':delta,'reload_check':check,**metadata}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print('RESULT',json.dumps({k:v for k,v in summary.items() if k not in ('datasets','source_sha256')}),flush=True)


if __name__=='__main__':main()
