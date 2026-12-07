"""Full v4 PPO: frozen-policy certified episode cohorts, atomic committed updates."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / 'src'))
import argparse
import json
import random
import shutil
import time
from pathlib import Path
import numpy as np
import torch
from classroom import final_policy
from classroom.policy import ActorCritic,act
from classroom.ppo import update
from classroom.semantic_runtime import SemanticSession
from classroom.value_warmup import discounted_returns,fit_value_head
from classroom.experiment import reload_check
from classroom.provenance import source_snapshot
from classroom.training_state import atomic_json,checkpoint,restore,digest,optimize_slice


def anchors(paths,schema):
    arrays={key:[] for key in ('obs','actions','masks','active','weights')};sources=[]
    for path in paths:
        meta=json.loads((Path(path).parent/'metadata.json').read_text())
        if meta['schema']!=schema:raise ValueError('Anchor schema mismatch')
        with np.load(path) as data:
            ids=np.unique(data['episode_ids']);held=ids[-max(1,len(ids)//4):]
            selected=~np.isin(data['episode_ids'],held)
            if not selected.any():raise ValueError('Empty training split')
            for key in arrays:
                arrays[key].append((data['sample_weights'] if key=='weights' else data[key])[selected].copy())
            sources.append({'path':path,'sha256':digest(path),'held_out_episodes':held.tolist(),'samples':int(selected.sum())})
    return {k:torch.as_tensor(np.concatenate(v),dtype=torch.long if k=='actions' else torch.float32) for k,v in arrays.items()},sources


def collect(session,model,minimum,phase,gamma):
    batch={k:[] for k in ('obs','actions','masks','active','logp','values','rewards','raw_rewards','dones')}
    certified=[]
    while len(batch['obs'])<minimum:
        local={k:[] for k in batch};state=session.reset(phase)
        while True:
            phi=final_policy.potential(session.raw,session.history)
            action,logp,value,masks,active=act(model,state)
            observation=state['observation'].copy()
            state,raw,done=session.step(action)
            next_phi=0. if done else final_policy.potential(session.raw,session.history)
            reward=raw+gamma*next_phi-phi
            for key,val in (('obs',observation),('actions',action),('logp',logp),('values',value),('masks',masks),
                            ('active',active),('rewards',reward),('raw_rewards',raw),('dones',done)):
                local[key].append(val)
            if done:break
        # step(done) returned only after result JSON and nonempty ABS validation.
        for key in batch:batch[key].extend(local[key])
        row=dict(session.native.episodes[-1]);row['training_return']=float(sum(local['rewards']));certified.append(row)
    return batch,certified


def evaluate_cached(session,model,games,phase,seed,greedy,out):
    path=out/('evaluation-'+phase+'.json')
    rows=json.loads(path.read_text())['episodes'] if path.exists() else []
    rng=torch.get_rng_state()
    try:
        for index in range(len(rows),games):
            torch.manual_seed(seed+index);state=session.reset(phase)
            while True:
                action,_,_,_,_=act(model,state,greedy=greedy);state,_,done=session.step(action)
                if done:
                    rows.append(dict(session.native.episodes[-1]));atomic_json(path,{'episodes':rows});break
    finally:torch.set_rng_state(rng)
    return {'games':len(rows),'wins':sum(r['win'] for r in rows),'mean_return':float(np.mean([r['return'] for r in rows])),
            'mean_steps':float(np.mean([r['steps'] for r in rows]))}


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',required=True);p.add_argument('--config',required=True)
    p.add_argument('--init-checkpoint',required=True);p.add_argument('--teacher',nargs='+',required=True)
    args=p.parse_args();out=Path(args.run_dir);out.mkdir(parents=True,exist_ok=True);(out/'checkpoints').mkdir(exist_ok=True)
    config=json.loads(Path(args.config).read_text());config['total_steps']=config['ppo_total_steps']
    if config['observation_schema']!=final_policy.SCHEMA or config['obs_dim']!=235:raise ValueError('Wrong v4 contract')
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.manual_seed(config['seed']);np.random.seed(config['seed']);random.seed(config['seed'])
    initial=torch.load(args.init_checkpoint,map_location='cpu')
    for key in ('obs_dim','hidden','observation_schema'):
        if initial['config'][key]!=config[key]:raise ValueError('Initial contract mismatch '+key)
    model=ActorCritic(config['obs_dim'],config['hidden']);model.load_state_dict(initial['model']);model.eval()
    teacher,sources=anchors(args.teacher,config['observation_schema'])
    # Actual loaded source/config/data must agree on every fresh-process resume.
    source=source_snapshot(out,__file__)
    identity={'source_sha256':source,'config_sha256':digest(args.config),'initial_sha256':digest(args.init_checkpoint),'teacher_sources':sources}
    if (out/'identity.json').exists():
        if json.loads((out/'identity.json').read_text())!=identity:raise ValueError('Source/config identity changed during run')
    else:atomic_json(out/'identity.json',identity)
    atomic_json(out/'config.json',config)
    atomic_json(out/'metadata.json',{'architecture':'Fixed public-state/history rule macro input; neural micro actions; no teacher overrides',
        'torch':torch.__version__,'device':'cpu','schema':final_policy.SCHEMA,'skill_id_both_camps':80115,'vendor_weights_used':False,
        'hero_ids':config.get('hero_ids',[config.get('hero_id',199)]),
        'opponent_hero_ids':config.get('opponent_hero_ids',config.get('hero_ids',[config.get('hero_id',199)])),
        'reward':'SDK reward + gamma*Phi(next)-Phi(current), terminal Phi=0; no button/combo bonuses',
        'simulator_seed_controlled':False,**identity})
    optimizer=torch.optim.Adam(model.parameters(),lr=config['learning_rate_start'],eps=1e-5)
    progress={'steps':0,'updates':[],'certified_episodes':[],'unused_tail_steps':0,'elapsed_training_seconds':0.}
    latest=out/'checkpoints/latest.pt'
    if latest.exists():progress=restore(latest,model,optimizer,identity)
    else:checkpoint(out/'checkpoints/initial.pt',model,optimizer,config,progress,identity)
    attempt=len(list((out/'attempts').glob('a*'))) if (out/'attempts').exists() else 0
    attempt_dir=out/'attempts'/('a%03d'%attempt);attempt_dir.mkdir(parents=True)
    session=SemanticSession(out.parent.name+'p%03d'%attempt,attempt_dir,config['observation_schema'],
        hero_ids=config.get('hero_ids'),opponent_hero_ids=config.get('opponent_hero_ids'),
        skill_id=config.get('skill_id_both_camps',80115),seed=config['seed'])
    try:
        initial_evaluation={}
        if not latest.exists():
            for greedy,label in ((True,'argmax'),(False,'sample')):
                initial_evaluation[label]=evaluate_cached(session,model,config['initial_eval_games_per_mode'],'initial_'+label,1000,greedy,out)
            atomic_json(out/'initial-evaluation.json',initial_evaluation)
            calibration_file=out/'value_calibration.npz'
            if calibration_file.exists():
                with np.load(str(calibration_file)) as data:obs=data['obs'].copy();rewards=data['rewards'].copy();dones=data['dones'].copy()
            else:
                batch,episodes=collect(session,model,config['warmup_steps'],'value_calibration',config['gamma'])
                obs=np.asarray(batch['obs']);rewards=batch['rewards'];dones=batch['dones']
                np.savez_compressed(str(out/'value_calibration.tmp.npz'),obs=obs,rewards=rewards,dones=dones)
                (out/'value_calibration.tmp.npz').replace(calibration_file)
                atomic_json(out/'value-calibration-episodes.json',episodes)
            returns=discounted_returns(rewards,dones,config['gamma'])
            calibration=fit_value_head(model,obs,returns,config['value_fit_epochs'])
            atomic_json(out/'value-calibration.json',calibration);print('VALUE_WARMUP',json.dumps(calibration),flush=True)
            optimizer=torch.optim.Adam(model.parameters(),lr=config['learning_rate_start'],eps=1e-5)
            torch.manual_seed(config['seed']+1)
            checkpoint(latest,model,optimizer,config,progress,identity)
            shutil.copy2(str(latest),str(out/'checkpoints/value-calibrated.pt'))
        started=time.monotonic();previous_elapsed=progress['elapsed_training_seconds']
        while True:
            steps=progress['steps']
            # Checkpoints commit before evaluation; an interrupted evaluation resumes
            # its certified games with the same committed policy.
            interval=config['intermediate_eval_interval']
            for boundary in range(interval,min(steps,config['total_steps']-1)+1,interval):
                if boundary>steps:continue
                marker=out/('intermediate-%d.json'%boundary)
                if marker.exists():continue
                result={}
                for greedy,label in ((True,'argmax'),(False,'sample')):
                    result[label]=evaluate_cached(session,model,config['intermediate_eval_games_per_mode'],
                        'intermediate_%d_%s'%(boundary,label),2000+boundary,greedy,out)
                atomic_json(marker,{'actual_steps':steps,'evaluation':result})
                shutil.copy2(str(latest),str(out/'checkpoints'/('steps-%d.pt'%steps)))
            if steps>=config['total_steps']:break
            batch,episodes=collect(session,model,config['rollout_steps'],'ppo_training',config['gamma'])
            count=min(len(batch['obs']),config['total_steps']-steps)
            optimized,bootstrap=optimize_slice(batch,count,config['gamma'],config['gae_lambda'])
            fraction=steps/max(1,config['total_steps']-1);current=dict(config)
            for dest,key in (('learning_rate','learning_rate'),('entropy_coef','entropy_coef'),('bc_coef','bc_coef')):
                current[dest]=config[key+'_start']+(config[key+'_end']-config[key+'_start'])*fraction
            for group in optimizer.param_groups:group['lr']=current['learning_rate']
            metrics=update(model,optimizer,optimized,current,teacher=teacher)
            metrics.update(update=len(progress['updates'])+1,env_steps=steps+count,optimized_samples=count,
                certified_cohort_samples=len(batch['obs']),unused_tail_steps=len(batch['obs'])-count,bootstrap=bootstrap,
                mean_raw_reward=float(np.mean(optimized['raw_rewards'])),mean_training_reward=float(np.mean(optimized['rewards'])),
                learning_rate=current['learning_rate'],entropy_coef=current['entropy_coef'],bc_coef=current['bc_coef'])
            progress['steps']+=count;progress['updates'].append(metrics);progress['certified_episodes'].extend(episodes)
            progress['unused_tail_steps']+=len(batch['obs'])-count
            progress['elapsed_training_seconds']=previous_elapsed+time.monotonic()-started
            metrics['elapsed_training_seconds']=progress['elapsed_training_seconds']
            checkpoint(latest,model,optimizer,config,progress,identity)
            # JSON is a convenience mirror; latest.pt is the transaction authority.
            atomic_json(out/'progress.json',progress)
            if len(progress['updates'])==1:np.savez_compressed(str(out/'first_rollout.npz'),**{k:np.asarray(v) for k,v in optimized.items()})
            print('PPO_UPDATE',json.dumps(metrics),flush=True)
        shutil.copy2(str(latest),str(out/'checkpoints/final.pt'))
        observation=session.example_obs
        if observation is None:
            with np.load(str(out/'value_calibration.npz')) as data:observation=data['obs'][0]
        restored,reload=reload_check(out/'checkpoints/final.pt',model,observation);result={}
        for greedy,label in ((True,'argmax'),(False,'sample')):
            result[label]=evaluate_cached(session,restored,config['final_eval_games_per_mode'],'final_'+label,3000,greedy,out)
        summary={'completed':True,'ppo_steps':progress['steps'],'updates':len(progress['updates']),
            'certified_training_games':len(progress['certified_episodes']),'unused_tail_steps':progress['unused_tail_steps'],
            'value_calibration':json.loads((out/'value-calibration.json').read_text()),
            'initial_evaluation':json.loads((out/'initial-evaluation.json').read_text()),'final_evaluation':result,'reload_check':reload,
            'all_parameter_deltas_positive':all(r['parameter_delta_l2']>0 for r in progress['updates']),
            'elapsed_training_seconds':progress['elapsed_training_seconds'],'limits':'Unpaired small evaluations, simulator seeds uncontrolled; no guaranteed improvement.'}
        atomic_json(out/'summary.json',summary);print('RESULT',json.dumps(summary),flush=True)
    except Exception as exc:
        atomic_json(attempt_dir/'failure.json',{'type':type(exc).__name__,'error':str(exc),'committed_steps':progress['steps']})
        session.native.stop_after_error();raise
    finally:
        if session.native.open:session.native.close()


if __name__=='__main__':main()
