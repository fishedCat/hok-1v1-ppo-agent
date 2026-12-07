"""Teacher collection, pure neural evaluation and actual student-state DAgger."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / 'src'))
import argparse
import collections
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from classroom.environment import GameSession
from classroom.policy import ActorCritic,act
from classroom.gongsunli import SCHEMA,History,GongsunliTeacher,features,snapshot
from classroom.capabilities import CapabilityAudit
from classroom.tactics import History,snapshot,TacticalAudit
from classroom.generic import GenericTeacher
from classroom.provenance import source_snapshot


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',required=True)
    p.add_argument('--games',type=int,default=5);p.add_argument('--checkpoint')
    p.add_argument('--dagger',action='store_true');p.add_argument('--teacher-mix',type=float,default=0)
    p.add_argument('--sample',action='store_true');p.add_argument('--seed',type=int,default=42)
    p.add_argument('--tactics',action='store_true')
    p.add_argument('--final-policy',action='store_true')
    p.add_argument('--hero-pool',default='199',help='逗号分隔的英雄 id，每局随机采样')
    p.add_argument('--opponent-hero-pool',default='',help='逗号分隔的对手英雄 id，空=与英雄池相同')
    p.add_argument('--skill-id',type=int,default=80115)
    args=p.parse_args();out=Path(args.run_dir);out.mkdir(parents=True,exist_ok=False)
    heroes=[int(x) for x in str(args.hero_pool).split(',') if x.strip()]
    opponents=[int(x) for x in str(args.opponent_hero_pool).split(',') if x.strip()] or list(heroes)
    schema=SCHEMA;feature_fn=features;teacher_type=GongsunliTeacher;history_type=History
    if args.tactics:
        from classroom import tactics
        schema=tactics.SCHEMA;feature_fn=tactics.features;teacher_type=tactics.GongsunliTeacher
    if args.final_policy:
        from classroom import final_policy
        schema=final_policy.SCHEMA;feature_fn=final_policy.features;teacher_type=final_policy.GongsunliTeacher;history_type=final_policy.History
    if args.dagger and not args.checkpoint:raise ValueError('DAgger requires a student checkpoint')
    if args.teacher_mix and not args.dagger:raise ValueError('Teacher mixing is only for explicitly labelled DAgger collection')
    torch.set_num_threads(1);torch.manual_seed(args.seed);rng=np.random.RandomState(args.seed)
    model=None
    if args.checkpoint:
        saved=torch.load(args.checkpoint,map_location='cpu')
        if saved['config'].get('observation_schema')!=schema:raise ValueError('Checkpoint observation schema mismatch')
        model=ActorCritic(saved['config']['obs_dim'],saved['config']['hidden']);model.load_state_dict(saved['model']);model.eval()
    session=GameSession(out.name,heroes[0],out,skill_id=args.skill_id,opponent_hero_id=opponents[0])
    data={k:[] for k in ('obs','actions','masks','active','episode_ids','sample_weights')};audits=[];reasons=[]
    metadata={'schema':schema,'hero':heroes[0],'heroes':heroes,'opponent_heroes':opponents,
              'mode':'dagger' if args.dagger else 'neural' if model else 'teacher',
              'skill_id_both_camps':args.skill_id,'checkpoint':args.checkpoint,'teacher_mix':args.teacher_mix,
              'neural_action_selection':'sample' if args.sample else 'argmax','seed':args.seed,
              'vendor_weights_used':False,'kernel_modified':False}
    if args.final_policy:metadata['architecture']='Fixed public-state macro intentions; neural micro actions. No teacher action override.'
    if args.checkpoint:metadata['checkpoint_sha256']=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
    metadata['source_sha256']=source_snapshot(out,__file__)
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    try:
        for game in range(args.games):
            hero=int(heroes[rng.randint(len(heroes))]);opp=int(opponents[rng.randint(len(opponents))])
            session.set_heroes(hero,opp,skill_id=args.skill_id)
            state=session.reset(metadata['mode']);history=history_type()
            if model is None or args.dagger:
                teacher=teacher_type() if hero==199 else GenericTeacher()
            else:
                teacher=None
            audit=CapabilityAudit();tactical_audit=TacticalAudit();counter=collections.Counter()
            obs,names=feature_fn(state,history,True)
            if game==0:
                (out/'feature-schema.json').write_text(json.dumps({'schema':schema,'obs_dim':len(obs),'names':names},indent=2))
            step=0;disagreements=0;student_steps=0
            with (out/('trajectory-%02d.jsonl'%game)).open('w') as trace:
                while True:
                    obs=feature_fn(state,history)
                    # In pure neural evaluation the teacher is never called.
                    label=teacher.decide(state,history) if model is None or args.dagger else None
                    if model:
                        student_state=dict(state);student_state['observation']=obs
                        action,_,_,_,_=act(model,student_state,greedy=not args.sample)
                        if label is not None:disagreements+=int(action[0]!=label[0])
                        if args.dagger and rng.rand()<args.teacher_mix:action=label;reason=teacher.last_reason
                        else:reason='student';student_steps+=1
                    else:action=label;reason=teacher.last_reason
                    counter[reason]+=1
                    if label is not None:
                        raw=np.asarray(state['legal_action'],dtype=np.float32)
                        masks=np.concatenate((raw[:76],raw[76:].reshape(12,8)[label[0]]))
                        sub=np.asarray(state['sub_action_mask'][int(label[0])],dtype=np.float32).copy();sub[0]=1
                        for i,(start,end) in enumerate(((0,12),(12,28),(28,44),(44,60),(60,76),(76,84))):
                            if not masks[start:end].any():
                                if sub[i]:raise ValueError('Teacher selected empty active head')
                                masks[start+int(label[i])]=1
                        for key,value in (('obs',obs),('actions',label.copy()),('masks',masks),('active',sub),('episode_ids',game)):
                            data[key].append(value)
                        weight=1.
                        if args.final_policy:
                            weight=2. if history.mode=='recover' else 1.5 if history.mode=='duel' else 1.
                            if 'combo_skill2' in teacher.last_reason:weight*=2.
                        data['sample_weights'].append(weight)
                    before=snapshot(state);state,_,done=session.step(action);after=snapshot(state)
                    history.transition(before,action,after);audit.update(before,action,after,reason)
                    tactical_audit.update(before,action,after,state)
                    if step%100==0 or action[0] in (4,5,6,8):
                        trace.write(json.dumps({'step':step,'frame':before['frame'],'hp':before['hp'],'x':before['x'],'z':before['z'],
                                                'action':action.tolist(),'reason':reason,'teacher_label':label.tolist() if label is not None else None})+'\n')
                    step+=1
                    if done:break
            result=audit.result();result.update(episode=game,match_id=session.episodes[-1]['match_id'],win=session.episodes[-1]['win'],
                                               hero=hero,opponent_hero=opp,
                                               student_executed_steps=student_steps,teacher_button_disagreements=disagreements,steps=step)
            result['tactics']=tactical_audit.result(history)
            if args.final_policy:
                result['intent']={'mode_changes':history.mode_changes,'move_reversals':history.reversals,
                                  'stationary_recovery_steps_away_from_goal':history.stationary_recovery_steps}
            audits.append(result);reasons.append(dict(counter))
            (out/'capabilities.json').write_text(json.dumps(audits,indent=2))
            print('CAPABILITY',json.dumps({'game':game,'win':result['win'],'counts':result['counts'],'reasons':dict(counter),
                                           'student_steps':student_steps,'disagreements':disagreements}),flush=True)
        if data['obs']:np.savez_compressed(str(out/'teacher.npz'),**{k:np.asarray(v) for k,v in data.items()})
        total=collections.Counter()
        for audit in audits:total.update(audit['counts'])
        summary={'completed':True,**metadata,'games':len(session.episodes),'wins':sum(x['win'] for x in session.episodes),
                 'samples':len(data['obs']),'capabilities':dict(total),'reasons':reasons,
                 'mean_return':float(np.mean([x['return'] for x in session.episodes]))}
        (out/'summary.json').write_text(json.dumps(summary,indent=2));print('RESULT',json.dumps(summary),flush=True)
    except Exception as exc:
        (out/'failure.json').write_text(json.dumps({'error':str(exc)}));session.stop_after_error();raise
    finally:
        if session.open:session.close()


if __name__=='__main__':main()
