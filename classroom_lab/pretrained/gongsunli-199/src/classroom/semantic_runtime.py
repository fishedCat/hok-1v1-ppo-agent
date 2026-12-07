"""One observation/history contract shared by on-policy training and evaluation."""
import json
from pathlib import Path
import numpy as np
from .environment import GameSession
from . import gongsunli,tactics,final_policy
from .policy import act
from .capabilities import CapabilityAudit


class SemanticSession:
    def __init__(self,run_id,out,schema):
        self.out=Path(out);self.native=GameSession(run_id,199,out,skill_id=80115)
        self.feature_fn=final_policy.features if schema==final_policy.SCHEMA else tactics.features if schema==tactics.SCHEMA else gongsunli.features if schema==gongsunli.SCHEMA else None
        self.history_type=final_policy.History if schema==final_policy.SCHEMA else tactics.History
        if self.feature_fn is None:raise ValueError('Unknown semantic schema')
        self.behavior=[];self.example_obs=None

    def reset(self,phase):
        self.raw=self.native.reset(phase);self.history=self.history_type()
        self.audit=CapabilityAudit();self.tactical=tactics.TacticalAudit()
        obs,names=self.feature_fn(self.raw,self.history,True)
        if self.example_obs is None:
            self.example_obs=obs.copy()
            (self.out/'feature-schema.json').write_text(json.dumps({'obs_dim':len(obs),'names':names},indent=2))
        return self.state()

    def state(self):
        state=dict(self.raw);state['observation']=self.feature_fn(self.raw,self.history);return state

    def step(self,action):
        before=tactics.snapshot(self.raw);self.raw,reward,done=self.native.step(action);after=tactics.snapshot(self.raw)
        self.history.transition(before,action,after);self.audit.update(before,action,after,'neural')
        self.tactical.update(before,action,after,self.raw)
        if done:
            row={'episode':dict(self.native.episodes[-1]),'capabilities':self.audit.result(),'tactics':self.tactical.result(self.history)}
            if isinstance(self.history,final_policy.History):
                row['intent']={'mode_changes':self.history.mode_changes,'move_reversals':self.history.reversals,
                    'stationary_recovery_steps_away_from_goal':self.history.stationary_recovery_steps}
            self.behavior.append(row)
            with (self.out/'behavior.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        return self.state(),reward,done


def evaluate(session,model,games,phase,seed,greedy):
    import torch
    rng=torch.get_rng_state();torch.manual_seed(seed);rows=[]
    try:
        for game in range(games):
            state=session.reset(phase)
            while True:
                action,_,_,_,_=act(model,state,greedy=greedy)
                state,_,done=session.step(action)
                if done:rows.append(session.native.episodes[-1]);break
    finally:torch.set_rng_state(rng)
    if not rows:return {'games':0,'wins':0}
    return {'games':len(rows),'wins':sum(x['win'] for x in rows),'mean_return':float(np.mean([x['return'] for x in rows])),
            'mean_steps':float(np.mean([x['steps'] for x in rows]))}
