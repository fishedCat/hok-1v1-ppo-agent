"""Gongsunli v2: explicit public-state features, history and independent teacher.

This does not change the SDK's 705-vector or load packaged models. The new
student has a separate, named semantic observation contract (see feature_names).
History is updated from actions actually executed, including during DAgger.
"""
import math
import numpy as np
from .rules import LaneRule, get_ego, distance, point_direction, masked_action

SCHEMA='gongsunli-public-semantic-v2'
BASE_SKILLS=(19910,19920,19930)


def units(state):
    h=get_ego(state);f=state['req_pb']
    heroes=sorted([v for v in f.hero_list if v.camp!=h.camp and v.hp>0],key=lambda v:v.config_id)
    soldiers=sorted([v for v in f.soldier_list if v.camp!=h.camp and v.hp>0],key=lambda v:v.runtime_id)[:4]
    organs=[v for v in f.organ_list if v.camp!=h.camp and v.hp>0]
    result=[(v,1,'hero') for v in heroes[:1]]+[(v,i+3,'soldier') for i,v in enumerate(soldiers)]
    if organs:result.append((min(organs,key=lambda v:distance(h,v)),7,'organ'))
    return result


def own_cakes(state):
    h=get_ego(state);sign=1 if int(h.camp)==1 else -1
    return [c for c in state['req_pb'].cake_list if c.location.x*sign<0]


def umbrella_out(h):
    """公孙离（199）的伞机制；其它英雄一律 False。

    之前直接比对 199 的 BASE_SKILLS，换英雄后所有技能 config_id 都不等于
    这三个值，会把“伞在外”误判为永远成立，进而把教师带进连招分支。
    """
    if int(getattr(h, 'config_id', 0)) != 199:
        return False
    return any(s.config_id != base for s, base in zip(list(h.skill)[:3], BASE_SKILLS))


class History:
    def __init__(self):
        self.recovering=False;self.anchor=None;self.cast_frame=-10000
        self.last_skill_frame=-10000;self.last_button=1;self.last_pack_frame=-10000

    def observe(self,state):
        h=get_ego(state);hp=h.hp/max(h.max_hp,1)
        if hp<.28 and h.hp>0:self.recovering=True
        if hp>.85 or h.hp<=0:self.recovering=False
        if not umbrella_out(h):self.anchor=None

    def transition(self,before,action,after):
        # Snapshots are ordinary dicts, because native SDK objects can be reused.
        self.last_button=int(action[0])
        if action[0] in (4,5,6):
            i=int(action[0])-4
            if before['skills'][i]['config_id']!=after['skills'][i]['config_id']:
                self.last_skill_frame=after['frame']
                if not before['out'] and after['out']:
                    self.cast_frame=after['frame']
                    self.anchor=(before['x'],before['z']) if action[0]==4 else None
        removed={c['id'] for c in before['cakes']}-{c['id'] for c in after['cakes']}
        if any(c['id'] in removed and math.hypot(before['x']-c['x'],before['z']-c['z'])<c['radius']+1500 for c in before['cakes']):
            self.last_pack_frame=after['frame']


def snapshot(state):
    h=get_ego(state)
    return {'frame':int(state['req_pb'].frame_no),'hp':int(h.hp),'max_hp':int(h.max_hp),
            'x':int(h.location.x),'z':int(h.location.z),'hurt':int(h.totalHurt),'out':umbrella_out(h),
            'skills':[{'config_id':int(s.config_id),'cooldown':int(s.cooldown),'usable':bool(s.usable)} for s in h.skill],
            'cakes':[{'id':int(c.config_id),'x':int(c.location.x),'z':int(c.location.z),'radius':int(c.radius)} for c in state['req_pb'].cake_list],
            'enemies':[{'x':int(v.location.x),'z':int(v.location.z)} for v in state['req_pb'].hero_list if v.camp!=h.camp and v.hp>0]}


def features(state,history,return_names=False):
    history.observe(state)
    h=get_ego(state);f=state['req_pb'];sign=1 if int(h.camp)==1 else -1
    values=[];names=[]
    def add(name,value):names.append(name);values.append(float(np.clip(value,-5,5)))
    add('hp',h.hp/max(h.max_hp,1));add('alive',h.hp>0)
    add('x',h.location.x*sign/33000);add('z',h.location.z*sign/33000)
    add('attack_range',h.atk_range/10000);add('recovering_history',history.recovering)
    add('umbrella_out',umbrella_out(h));add('since_skill',min(90,int(f.frame_no)-history.last_skill_frame)/90)
    add('since_pack',min(90,int(f.frame_no)-history.last_pack_frame)/90)
    add('anchor_known',history.anchor is not None)
    for axis,coord in zip(('x','z'),(h.location.x,h.location.z)):
        anchor=history.anchor[0 if axis=='x' else 1] if history.anchor else coord
        add('anchor_d'+axis,(anchor-coord)*sign/10000)
    for i in range(12):add('previous_button_'+str(i),history.last_button==i)
    for i,s in enumerate(h.skill):
        add('skill%d_level'%i,s.level/6);add('skill%d_cd'%i,s.cooldown/max(s.cooldown_max,1))
        add('skill%d_usable'%i,s.usable)
        if i<3:add('skill%d_is_base'%i,s.config_id==BASE_SKILLS[i])
    for slot in (1,3,4,5,6,7):
        match=next((u for u,j,k in units(state) if j==slot),None)
        add('target%d_present'%slot,match is not None)
        for name,value in (('dx',(match.location.x-h.location.x)*sign/10000 if match else 0),
                           ('dz',(match.location.z-h.location.z)*sign/10000 if match else 0),
                           ('distance',distance(h,match)/10000 if match else 0),
                           ('hp',match.hp/max(match.max_hp,1) if match else 0)):
            add('target%d_%s'%(slot,name),value)
    cakes=own_cakes(state)
    c=min(cakes,key=lambda c:distance(h,c)) if cakes else None
    add('own_pack_available',c is not None)
    add('own_pack_dx',(c.location.x-h.location.x)*sign/10000 if c else 0)
    add('own_pack_dz',(c.location.z-h.location.z)*sign/10000 if c else 0)
    add('own_pack_distance',distance(h,c)/10000 if c else 0)
    organs=[v for v in f.organ_list if v.camp!=h.camp and v.hp>0]
    tower=min(organs,key=lambda v:distance(h,v)) if organs else None
    wave=any(v.camp==h.camp and v.hp>0 and tower is not None and distance(v,tower)<8500 for v in f.soldier_list)
    add('allied_wave_at_enemy_tower',wave)
    for i,b in enumerate(state['legal_action'][:12]):add('button_legal_'+str(i),b)
    for i,b in enumerate(np.asarray(state['legal_action'][76:]).reshape(-1)):add('target_legal_'+str(i),b)
    result=np.asarray(values,dtype=np.float32)
    if not np.isfinite(result).all():raise ValueError('Invalid semantic observation')
    return (result,names) if return_names else result


class GongsunliTeacher:
    def __init__(self):self.lane=LaneRule();self.last_reason=''

    def decide(self,state,history):
        history.observe(state);h=get_ego(state);f=state['req_pb'];hp=h.hp/max(h.max_hp,1)
        sign=1 if int(h.camp)==1 else -1;b=np.asarray(state['legal_action'])[:12]
        choices=units(state);enemies=[v for v,j,k in choices if k=='hero']
        enemy=min(enemies,key=lambda v:distance(h,v)) if enemies else None
        ed=distance(h,enemy) if enemy else 1e9
        def emit(reason,button,move=(8,8),aim=(8,8),target=0):
            self.last_reason=reason;return masked_action(state,button,move=move,aim=aim,target=target)
        if h.hp<=0:return emit('dead_wait',1)
        # Pack is a visible world object. No guessed spawn timer or hidden data.
        cakes=own_cakes(state)
        if cakes and hp<.78 and int(f.frame_no)-history.last_pack_frame>75:
            c=min(cakes,key=lambda v:distance(h,v))
            safe=not enemy or distance(enemy,c)>5500
            if safe:
                return emit('seek_health_pack',2,move=point_direction(c.location.x-h.location.x,c.location.z-h.location.z))
        if hp<.50 and b[7]:return emit('heal',7)
        if history.recovering:
            back=point_direction(-sign*32000-h.location.x,-sign*32000-h.location.z)
            if ed<6500 and b[8]:return emit('flash_escape',8,aim=back)
            if ed<7000 and not umbrella_out(h) and b[4]:return emit('skill1_escape',4,aim=back,target=1)
            if ed<4500 and not umbrella_out(h) and b[6]:
                return emit('skill3_peel',6,aim=point_direction(enemy.location.x-h.location.x,enemy.location.z-h.location.z),target=1)
            if math.hypot(-sign*32000-h.location.x,-sign*32000-h.location.z)<1200:return emit('recover_at_base',1)
            return emit('retreat',2,move=back)
        # Return only to a confirmed Skill1 origin, with a safety check. The
        # rotating Skill2 / thrown Skill3 umbrella is not treated as that origin.
        if umbrella_out(h) and history.anchor and int(f.frame_no)-history.cast_frame>=24 and b[4]:
            ax,az=history.anchor
            anchor_enemy=math.hypot(enemy.location.x-ax,enemy.location.z-az) if enemy else 1e9
            towers=[v for v in f.organ_list if v.camp!=h.camp and v.hp>0]
            tower_safe=all(math.hypot(v.location.x-ax,v.location.z-az)>8000 for v in towers)
            if tower_safe and (anchor_enemy>ed or anchor_enemy>5500):return emit('skill1_safe_return',4)
        # Weave autos between casts, and do not use mobility on buildings.
        if not umbrella_out(h) and int(f.frame_no)-history.last_skill_frame>=12:
            close=[(u,j,k) for u,j,k in choices if k!='organ' and distance(h,u)<7000]
            if close:
                u,j,k=min(close,key=lambda x:(0 if x[2]=='hero' else 1,distance(h,x[0])))
                d=distance(h,u);aim=point_direction(u.location.x-h.location.x,u.location.z-h.location.z)
                if enemy and ed<4500 and b[6]:return emit('skill3_peel',6,aim=aim,target=j)
                if b[5] and (ed<6500 or sum(k=='soldier' for _,_,k in close)>=2):return emit('skill2_combat',5)
                if b[4] and enemy and ed<7000:
                    # Lateral repositioning keeps distance, rather than dashing
                    # directly through an enemy tower or into the enemy hero.
                    dx,dz=u.location.x-h.location.x,u.location.z-h.location.z
                    side=point_direction(-dz,dx)
                    return emit('skill1_reposition',4,aim=side,target=j)
        # Reuse the validated lane baseline, but its common skill was not flash.
        # Suppress that inherited unconditional cast and preserve the new memory.
        modified=dict(state);raw=np.asarray(state['legal_action']).copy();raw[8]=0;raw[7]=0;modified['legal_action']=raw
        self.lane.retreating=history.recovering
        action=self.lane.decide(modified);self.last_reason=self.lane.last_reason
        return action
