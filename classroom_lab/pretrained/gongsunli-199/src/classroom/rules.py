"""Original lane policy using only the public SDK state/action interface.

Action and target indices follow the Apache-2.0 upstream agent_demo.py.
No Gamecore assets, weights, binaries or recorded ABS files are read here.
"""
import math
import numpy as np


def distance(a,b):
    return math.hypot(a.location.x-b.location.x,a.location.z-b.location.z)


def get_ego(state):
    return next(hero for hero in state['req_pb'].hero_list if hero.runtime_id==state['player_id'])


def point_direction(dx,dz):
    scale=max(abs(dx),abs(dz),1)
    return int(np.clip(round(8+7*dx/scale),0,15)),int(np.clip(round(8+7*dz/scale),0,15))


def masked_action(state,button,move=(8,8),aim=(8,8),target=0):
    raw=np.asarray(state['legal_action'])
    masks=list(np.split(raw,[12,28,44,60,76]))
    if not masks[0][button]:
        button=1 if masks[0][1] else int(np.flatnonzero(masks[0])[0])
    masks[-1]=masks[-1].reshape(12,8)[button]
    desired=[button,move[0],move[1],aim[0],aim[1],target]
    result=[]
    for preferred,mask in zip(desired,masks):
        legal=np.flatnonzero(mask)
        result.append(int(preferred) if mask[preferred] else int(legal[0]) if len(legal) else 0)
    return np.asarray(result,dtype=np.int64)


class LaneRule:
    def __init__(self,style='farm'):
        self.style=style
        self.retreating=False
        self.last_reason=''

    def reset(self):
        self.retreating=False

    def decide(self,state):
        ego=get_ego(state)
        frame=state['req_pb']
        camp=ego.camp
        sign=1 if int(camp)==1 else -1
        hp=ego.hp/max(1,ego.max_hp)
        raw=np.asarray(state['legal_action'])
        buttons=raw[:12]
        targets=raw[76:].reshape(12,8)
        # Maintain recovery hysteresis to avoid jitter at a single HP threshold.
        if hp<0.28:self.retreating=True
        if hp>0.85:self.retreating=False
        if ego.hp<=0:
            self.last_reason='dead_wait'
            return masked_action(state,1)
        if hp<0.75 and buttons[7]:
            self.last_reason='heal'
            return masked_action(state,7)
        if self.retreating:
            self.last_reason='retreat'
            dx,dz=-sign*32000-ego.location.x,-sign*32000-ego.location.z
            return masked_action(state,2,move=point_direction(dx,dz))
        enemy_heroes=sorted([hero for hero in frame.hero_list if hero.camp!=camp and hero.hp>0],key=lambda h:h.config_id)
        enemy_soldiers=sorted([soldier for soldier in frame.soldier_list if soldier.camp!=camp and soldier.hp>0],key=lambda s:s.runtime_id)[:4]
        organs=[organ for organ in frame.organ_list if organ.camp!=camp and organ.hp>0]
        own_soldiers=[soldier for soldier in frame.soldier_list if soldier.camp==camp and soldier.hp>0]
        attack_range=max(1000,float(ego.atk_range))
        candidates=[(hero,1,'hero') for hero in enemy_heroes[:1]]
        candidates += [(soldier,3+index,'soldier') for index,soldier in enumerate(enemy_soldiers)]
        if organs:candidates.append((min(organs,key=lambda organ:distance(ego,organ)),7,'organ'))
        in_range=[(unit,slot,kind) for unit,slot,kind in candidates
                  if distance(ego,unit)<=attack_range+400 and targets[3,slot]]
        if in_range:
            # Farm the lane; punish a nearby hero after clearing the wave.
            def priority(candidate):
                unit,slot,kind=candidate
                rank={'soldier':0,'hero':1,'organ':2}[kind]
                if self.style=='aggressive':rank={'hero':0,'soldier':1,'organ':2}[kind]
                return rank,unit.hp,distance(ego,unit)
            unit,slot,kind=min(in_range,key=priority)
            if buttons[8] and kind!='organ':
                self.last_reason='common_skill'
                return masked_action(state,8,target=slot)
            # Use non-displacement skills on Luban only; 199's mobility skills
            # need a separate controller and are intentionally not guessed.
            if ego.config_id==112 and kind!='organ':
                for skill in (4,5,6):
                    if buttons[skill] and targets[skill,slot]:
                        self.last_reason='skill_'+str(skill)
                        return masked_action(state,skill,aim=(8,8),target=slot)
            self.last_reason='attack_'+kind
            return masked_action(state,3,target=slot)
        # Do not walk alone into an enemy tower when there is no allied wave.
        if organs:
            organ=min(organs,key=lambda organ:distance(ego,organ))
            tower_distance=distance(ego,organ)
            allied_near=any(distance(soldier,organ)<8500 for soldier in own_soldiers)
            if tower_distance<8200 and not allied_near:
                self.last_reason='wait_for_wave'
                if tower_distance<7200:
                    return masked_action(state,2,move=point_direction(ego.location.x-organ.location.x,ego.location.z-organ.location.z))
                return masked_action(state,1)
        if enemy_soldiers:
            unit=min(enemy_soldiers,key=lambda soldier:distance(ego,soldier))
            destination=(unit.location.x,unit.location.z)
        elif organs:
            unit=min(organs,key=lambda organ:distance(ego,organ))
            destination=(unit.location.x,unit.location.z)
        else:
            destination=(sign*19820,sign*19820)
        self.last_reason='advance'
        return masked_action(state,2,move=point_direction(destination[0]-ego.location.x,destination[1]-ego.location.z))
