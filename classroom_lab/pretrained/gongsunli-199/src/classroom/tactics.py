"""Public-state tactical extension. V2 and its 191-feature checkpoints stay intact."""
import collections
import math
import numpy as np
from . import gongsunli as base
from .rules import get_ego,distance,point_direction,masked_action

SCHEMA='gongsunli-public-tactics-v3'


def snapshot(state):
    r=base.snapshot(state);h=get_ego(state)
    r.update(attack_cd=int(h.common_skill.cooldown),attack_cd_max=int(h.common_skill.cooldown_max),
             hero_damage=int(h.totalHurtToHero),hero_received=int(h.totalBeHurtByHero),
             level=int(h.level),money=int(h.moneyCnt),deaths=int(h.deadCnt),kills=int(h.killCnt))
    for e in r['enemies']:
        enemy=next(v for v in state['req_pb'].hero_list if v.camp!=h.camp and v.hp>0 and v.location.x==e['x'] and v.location.z==e['z'])
        e.update(hp=int(enemy.hp),max_hp=int(enemy.max_hp),level=int(enemy.level),money=int(enemy.moneyCnt))
    return r


class History(base.History):
    def __init__(self):
        super().__init__();self.last_auto_frame=-10000;self.last_damage_frame=-10000
        self.anchor_autos=0;self.anchor_skill2=False;self.autos_after_skill2=0
        self.recent_taken=0.;self.recent_dealt=0.;self.poke=None;self.pokes=[]

    def transition(self,b,a,n):
        super().transition(b,a,n)
        taken=max(0,n['hero_received']-b['hero_received']);dealt=max(0,n['hero_damage']-b['hero_damage'])
        self.recent_taken=.85*self.recent_taken+taken/max(b['max_hp'],1)
        self.recent_dealt=.85*self.recent_dealt+dealt/max(b['max_hp'],1)
        if taken:self.last_damage_frame=n['frame']
        if int(a[0])==4 and not b['out'] and n['out']:
            self.anchor_autos=0;self.anchor_skill2=False;self.autos_after_skill2=0
            self.poke={'start_frame':n['frame'],'start_hp':b['hp'],'start_max_hp':b['max_hp'],
                       'damage_start':b['hero_damage'],'received_start':b['hero_received'],'auto_launches':0,'skill2_confirmed':False,
                       'auto_before_skill2':False}
        # Auto cooldown renewal can occur without a new Attack command: native
        # auto attacks persist. Count actual renewal, not just pressed buttons.
        if n['attack_cd']>b['attack_cd']+200 and n['hp']>0:
            self.last_auto_frame=n['frame']
            if self.poke:
                self.anchor_autos+=1;self.poke['auto_launches']+=1
                if self.anchor_skill2:self.autos_after_skill2+=1
        if int(a[0])==5 and b['out'] and self.poke and n['skills'][1]['cooldown']>b['skills'][1]['cooldown']+1000:
            self.poke['auto_before_skill2']=self.anchor_autos>=1
            self.anchor_skill2=True;self.autos_after_skill2=0;self.poke['skill2_confirmed']=True
        if self.poke and (not n['out'] or n['hp']<=0):
            event=dict(self.poke);event.update(end_frame=n['frame'],damage_dealt=n['hero_damage']-self.poke['damage_start'],
                damage_received=n['hero_received']-self.poke['received_start'],returned=int(a[0])==4 and b['out'] and not n['out'],
                died=n['hp']<=0)
            event['full_sequence']=event['returned'] and event['skill2_confirmed'] and event['auto_before_skill2'] and self.anchor_autos>=2 and self.autos_after_skill2>=1
            self.pokes.append(event);self.poke=None;self.anchor_autos=0;self.anchor_skill2=False;self.autos_after_skill2=0


def features(state,history,return_names=False):
    first,names=base.features(state,history,True);h=get_ego(state);f=state['req_pb'];vals=list(first)
    def add(name,value):names.append(name);vals.append(float(np.clip(value,-5,5)))
    enemies=[v for v in f.hero_list if v.camp!=h.camp and v.hp>0]
    enemy=min(enemies,key=lambda v:distance(h,v)) if enemies else None
    frame=int(f.frame_no)
    add('own_level',h.level/15);add('own_money',h.moneyCnt/10000);add('own_physical_attack',h.phy_atk/1000)
    add('auto_cd',h.common_skill.cooldown/max(h.common_skill.cooldown_max,1));add('auto_usable',h.common_skill.usable)
    add('since_auto',min(30,frame-history.last_auto_frame)/30)
    add('since_received_hero_damage',min(60,frame-history.last_damage_frame)/60)
    add('recent_received_hero_damage',history.recent_taken);add('recent_dealt_hero_damage',history.recent_dealt)
    add('anchor_auto_count',min(history.anchor_autos,3)/3);add('skill2_during_anchor',history.anchor_skill2)
    add('autos_after_skill2',min(history.autos_after_skill2,2)/2)
    add('enemy_level',enemy.level/15 if enemy else 0)
    add('money_advantage',(h.moneyCnt-enemy.moneyCnt)/5000 if enemy else 0)
    add('level_advantage',(h.level-enemy.level)/5 if enemy else 0)
    add('enemy_attack_range',enemy.atk_range/10000 if enemy else 0)
    add('enemy_auto_cd',enemy.common_skill.cooldown/max(enemy.common_skill.cooldown_max,1) if enemy else 0)
    for i in range(3):
        add('enemy_skill%d_usable'%i,enemy.skill[i].usable if enemy else 0)
        add('enemy_skill%d_cd'%i,enemy.skill[i].cooldown/max(enemy.skill[i].cooldown_max,1) if enemy else 0)
    own=[v for v in f.soldier_list if v.camp==h.camp and v.hp>0]
    other=[v for v in f.soldier_list if v.camp!=h.camp and v.hp>0]
    add('nearby_allied_soldiers',sum(distance(h,v)<9000 for v in own)/4)
    add('nearby_enemy_soldiers',sum(distance(h,v)<9000 for v in other)/4)
    add('nearby_last_hit_candidates',sum(distance(h,v)<h.atk_range and v.hp<2*h.phy_atk for v in other)/4)
    towers=[v for v in f.organ_list if v.camp!=h.camp and v.hp>0]
    if history.anchor:
        ax,az=history.anchor
        add('anchor_enemy_distance',math.hypot(enemy.location.x-ax,enemy.location.z-az)/10000 if enemy else 5)
        add('anchor_tower_distance',min([math.hypot(v.location.x-ax,v.location.z-az) for v in towers]+[50000])/10000)
    else:add('anchor_enemy_distance',0);add('anchor_tower_distance',0)
    result=np.asarray(vals,dtype=np.float32)
    if not np.isfinite(result).all():raise ValueError('Non-finite tactical observation')
    return (result,names) if return_names else result


class GongsunliTeacher:
    def __init__(self):self.fallback=base.GongsunliTeacher();self.last_reason=''

    def decide(self,state,history):
        history.observe(state);h=get_ego(state);f=state['req_pb'];frame=int(f.frame_no)
        b=np.asarray(state['legal_action']);targets=b[76:].reshape(12,8);hp=h.hp/max(h.max_hp,1)
        enemy=next((u for u,j,k in base.units(state) if k=='hero'),None)
        ed=distance(h,enemy) if enemy else 1e9;ehp=enemy.hp/max(enemy.max_hp,1) if enemy else 1
        sign=1 if int(h.camp)==1 else -1
        towers=[v for v in f.organ_list if v.camp!=h.camp and v.hp>0]
        tower=min(towers,key=lambda v:distance(h,v)) if towers else None
        own_wave=bool(tower and any(v.camp==h.camp and v.hp>0 and distance(v,tower)<8500 for v in f.soldier_list))
        def emit(reason,button,move=(8,8),aim=(8,8),target=0):
            self.last_reason=reason;return masked_action(state,button,move=move,aim=aim,target=target)
        def retreat(reason):
            return emit(reason,2,move=point_direction(-sign*32000-h.location.x,-sign*32000-h.location.z))
        if h.hp<=0:return emit('dead_wait',1)
        # An existing Skill1 window is managed from executed-action history.
        if base.umbrella_out(h) and history.anchor:
            ax,az=history.anchor
            anchor_enemy=math.hypot(enemy.location.x-ax,enemy.location.z-az) if enemy else 1e9
            anchor_safe=all(math.hypot(t.location.x-ax,t.location.z-az)>8000 for t in towers) and anchor_enemy>4000
            danger=hp<.48 or history.recent_taken>.10 or (tower is not None and distance(h,tower)<8000 and not own_wave)
            elapsed=frame-history.cast_frame
            if danger:
                if b[4] and anchor_safe:return emit('combo_abort_safe_return',4)
                return retreat('combo_abort_move')
            if b[4] and anchor_safe and (history.autos_after_skill2>=1 or elapsed>=39 or (history.anchor_autos>=1 and ed>8500)):
                return emit('combo_return_after_trade',4)
            if history.anchor_autos>=1 and not history.anchor_skill2 and b[5] and ed<6500 and frame-history.last_auto_frame>=3:
                return emit('combo_skill2_after_auto',5)
            if b[3] and targets[3,1] and enemy and ed<=h.atk_range+200:
                return emit('combo_auto',3,target=1)
            if frame-history.last_auto_frame<=3:return emit('combo_hold_attack',1)
            if enemy and ed>h.atk_range and ed<9000 and elapsed<27:
                return emit('combo_close_for_auto',2,move=point_direction(enemy.location.x-h.location.x,enemy.location.z-h.location.z))
            return emit('combo_wait_or_expire',1)
        # Basic recovery and pack controller has priority over starting a trade.
        if hp<.55 or history.recovering or (base.own_cakes(state) and hp<.78):
            action=self.fallback.decide(state,history);self.last_reason=self.fallback.last_reason;return action
        if tower and distance(h,tower)<8000 and not own_wave:return retreat('avoid_uncovered_tower')
        low_minions=[u for u,j,k in base.units(state) if k=='soldier' and distance(h,u)<h.atk_range and u.hp<2*h.phy_atk]
        favorable=enemy is not None and hp>=ehp-.08 and h.level>=enemy.level-1 and h.moneyCnt>=.85*enemy.moneyCnt
        # Do not chase into a tower, even with a low enemy HP bar.
        if enemy and ehp<.22 and hp>.60 and ed<9500 and all(distance(enemy,t)>8500 for t in towers):
            if b[3] and targets[3,1] and ed<h.atk_range+200:return emit('limited_finish_auto',3,target=1)
            if not base.umbrella_out(h) and b[4]:
                return emit('limited_finish_skill1',4,aim=point_direction(enemy.location.x-h.location.x,enemy.location.z-h.location.z),target=1)
        if favorable and not low_minions and hp>.62 and 4000<ed<8500 and not base.umbrella_out(h) and b[4]:
            dx,dz=enemy.location.x-h.location.x,enemy.location.z-h.location.z
            vx,vz=dx+.70*dz,dz-.70*dx;scale=max(math.hypot(vx,vz),1)
            landing=(h.location.x+4500*vx/scale,h.location.z+4500*vz/scale)
            if all(math.hypot(t.location.x-landing[0],t.location.z-landing[1])>8000 for t in towers):
                return emit('safe_poke_skill1',4,aim=point_direction(vx,vz),target=1)
        # Reposition between confirmed attacks, but preserve one decision interval
        # after launch. This is a conservative kite, not a measured animation cancel.
        if enemy and not favorable and ed<h.atk_range and frame-history.last_auto_frame>3 and h.common_skill.cooldown>0:
            return emit('kite_unfavorable_trade',2,move=point_direction(h.location.x-enemy.location.x,h.location.z-enemy.location.z))
        modified=dict(state);raw=b.copy();raw[4]=0;modified['legal_action']=raw
        action=self.fallback.decide(modified,history);self.last_reason=self.fallback.last_reason
        return action


class TacticalAudit:
    def __init__(self):self.counts=collections.Counter();self.final=None

    def update(self,b,a,n,state):
        h=get_ego(state);self.final=n
        if n['attack_cd']>b['attack_cd']+200 and n['hp']>0:self.counts['confirmed_auto_launches']+=1
        tower=[v for v in state['req_pb'].organ_list if v.camp!=h.camp and v.hp>0 and distance(h,v)<8000]
        if any(not any(s.camp==h.camp and s.hp>0 and distance(s,t)<8500 for s in state['req_pb'].soldier_list) for t in tower):
            self.counts['steps_near_uncovered_enemy_structure']+=1

    def result(self,history):
        done=history.pokes
        return {'audit_version':2,'counts':dict(self.counts),'poke_windows':done,'summary':{
            'poke_windows':len(done),'full_sequences':sum(bool(x['full_sequence']) for x in done),
            'returned_windows':sum(bool(x['returned']) for x in done),'deaths_during_poke':sum(bool(x['died']) for x in done),
            'poke_hero_damage_dealt':sum(x['damage_dealt'] for x in done),'poke_hero_damage_received':sum(x['damage_received'] for x in done),
            'deaths':self.final['deaths'] if self.final else 0,'kills':self.final['kills'] if self.final else 0,
            'hero_damage':self.final['hero_damage'] if self.final else 0,
            'hero_damage_received':self.final['hero_received'] if self.final else 0},
            'note':'Poke windows are descriptive, not causal skill damage. Auto launches use public cooldown renewal, not attack-button count.'}
