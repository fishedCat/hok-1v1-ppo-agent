"""Final demo contract: persistent public-state intentions + neural micro actions.

The director is explicitly a rule-based macro input, shared by teacher and
student. It never replaces an action selected by the neural policy.
"""
import math
import collections
import numpy as np
from . import gongsunli as base,tactics
from .rules import get_ego,distance,point_direction,masked_action

SCHEMA='gongsunli-intent-assisted-v4'
MODES=('recover','duel','clear','push')
snapshot=tactics.snapshot


class History(tactics.History):
    def __init__(self):
        super().__init__();self.mode='clear';self.mode_since=0;self.last_observed_frame=None
        self.recovery_active=False;self.recovery_goal='base';self.goal=(-32000.,-32000.)
        self.target_id=None;self.mode_changes=[];self.positions=collections.deque(maxlen=60)
        self.reversals=0;self.last_move=None;self.stationary_recovery_steps=0

    def observe(self,state):
        frame=int(state['req_pb'].frame_no)
        if self.last_observed_frame==frame:return
        self.last_observed_frame=frame
        super().observe(state)
        h=get_ego(state);f=state['req_pb'];hp=h.hp/max(h.max_hp,1);sign=1 if int(h.camp)==1 else -1
        enemy=next((u for u,j,k in base.units(state) if k=='hero'),None)
        ed=distance(h,enemy) if enemy else 1e9
        home=(-sign*32000.,-sign*32000.)
        previous=self.mode
        if h.hp<=0:
            self.recovery_active=False;self.target_id=None;self.mode='clear';self.goal=home
        else:
            if self.recovery_active and hp>=.88:
                self.recovery_active=False;self.target_id=None
            if not self.recovery_active and hp<=.54:
                self.recovery_active=True;self.recovery_goal='base'
                cakes=[c for c in base.own_cakes(state) if distance(h,c)<20000 and (not enemy or distance(enemy,c)>7000)]
                if cakes and hp>.30:
                    c=min(cakes,key=lambda c:distance(h,c));self.recovery_goal='pack';self.target_id=int(c.config_id)
                    self.goal=(float(c.location.x),float(c.location.z))
            if self.recovery_active:
                self.mode='recover'
                if self.recovery_goal=='pack':
                    c=next((c for c in base.own_cakes(state) if int(c.config_id)==self.target_id),None)
                    if c is None or (enemy and distance(enemy,c)<6500):
                        self.recovery_goal='base';self.target_id=None
                # Once a pack is consumed or invalid, commit to the spring;
                # never turn back toward a newly spawned pack in this episode.
                if self.recovery_goal=='base':self.goal=home
            else:
                enemy_organs=[v for v in f.organ_list if v.camp!=h.camp and v.hp>0]
                tower=min(enemy_organs,key=lambda v:distance(h,v)) if enemy_organs else None
                # 硬规则：站在敌方塔下且没有己方兵线掩护时，意图强制切到"离开"。
                danger_tower=next((t for t in enemy_organs if distance(h,t)<8200 and not any(
                    s.camp==h.camp and s.hp>0 and distance(s,t)<8500 for s in f.soldier_list)),None)
                if danger_tower is not None:
                    self.mode='clear';self.target_id=None
                    self.goal=(float(danger_tower.location.x-sign*9000),float(danger_tower.location.z-sign*9000))
                    self.recovering=self.recovery_active
                    if self.mode!=previous:
                        self.mode_since=frame;self.mode_changes.append({'frame':frame,'from':previous,'to':self.mode,'hp':float(hp)})
                    return
                candidates=[(u,j,k) for u,j,k in base.units(state) if k=='soldier']
                own_organs=[v for v in f.organ_list if v.camp==h.camp and v.hp>0]
                urgent=[u for u,j,k in candidates if any(distance(u,t)<7000 for t in own_organs) and distance(h,u)<11000]
                last_hits=[u for u,j,k in candidates if distance(h,u)<h.atk_range and u.hp<1.25*h.phy_atk]
                enemy_safe=enemy is not None and all(distance(enemy,t)>8500 for t in enemy_organs)
                desired='clear' if urgent or last_hits else 'duel' if enemy_safe and ed<14500 and hp>.58 else 'clear' if candidates else 'push'
                # Retain a goal for 30 frames (~2 game seconds), unless an
                # immediate nearby threat or invalid target requires a switch.
                valid_duel=self.mode=='duel' and enemy_safe and ed<17500
                valid_clear=self.mode=='clear' and any(int(u.runtime_id)==self.target_id for u,j,k in candidates)
                retain=frame-self.mode_since<30 and (valid_duel or valid_clear)
                if enemy_safe and ed<6000 and not urgent:desired='duel';retain=False
                if not retain:self.mode=desired
                if self.mode=='duel' and enemy:
                    self.target_id=int(enemy.runtime_id);self.goal=(float(enemy.location.x),float(enemy.location.z))
                elif self.mode=='clear' and candidates:
                    chosen=next((u for u,j,k in candidates if int(u.runtime_id)==self.target_id),None)
                    if chosen is None or not retain:
                        pool=urgent or last_hits or [u for u,j,k in candidates]
                        chosen=min(pool,key=lambda u:(u.hp if u in last_hits else distance(h,u)))
                    self.target_id=int(chosen.runtime_id);self.goal=(float(chosen.location.x),float(chosen.location.z))
                elif tower:
                    self.mode='push';self.target_id=int(tower.runtime_id)
                    covered=any(s.camp==h.camp and s.hp>0 and distance(s,tower)<8500 for s in f.soldier_list)
                    self.goal=(float(tower.location.x),float(tower.location.z)) if covered else (float(tower.location.x-sign*8500),float(tower.location.z-sign*8500))
                else:self.mode='push';self.goal=(sign*19820.,sign*19820.);self.target_id=None
        self.recovering=self.recovery_active
        if self.mode!=previous:
            self.mode_since=frame;self.mode_changes.append({'frame':frame,'from':previous,'to':self.mode,'hp':float(hp)})

    def transition(self,b,a,n):
        super().transition(b,a,n)
        if a[0]==2:
            vector=np.asarray([int(a[1])-8,int(a[2])-8],dtype=float)
            if self.last_move is not None and np.dot(vector,self.last_move)<-20:self.reversals+=1
            self.last_move=vector
        if self.mode=='recover' and n['hp']>0 and n['hp']<.85*n['max_hp']:
            moved=math.hypot(n['x']-b['x'],n['z']-b['z'])
            if moved<100 and math.hypot(n['x']-self.goal[0],n['z']-self.goal[1])>2000:self.stationary_recovery_steps+=1
        self.positions.append((n['x'],n['z']))


def features(state,history,return_names=False):
    first,names=tactics.features(state,history,True);h=get_ego(state);f=state['req_pb']
    sign=1 if int(h.camp)==1 else -1;vals=list(first)
    def add(name,value):names.append(name);vals.append(float(np.clip(value,-5,5)))
    for mode in MODES:add('committed_mode_'+mode,history.mode==mode)
    add('mode_age',min(120,int(f.frame_no)-history.mode_since)/120)
    add('recover_until_healthy',history.recovery_active)
    add('recovery_goal_is_pack',history.recovery_goal=='pack' and history.recovery_active)
    add('goal_dx',(history.goal[0]-h.location.x)*sign/30000)
    add('goal_dz',(history.goal[1]-h.location.z)*sign/30000)
    add('goal_distance',math.hypot(history.goal[0]-h.location.x,history.goal[1]-h.location.z)/30000)
    for slot in (1,3,4,5,6,7):
        u=next((u for u,j,k in base.units(state) if j==slot),None)
        add('committed_target_slot_'+str(slot),u is not None and int(u.runtime_id)==history.target_id)
    result=np.asarray(vals,dtype=np.float32)
    return (result,names) if return_names else result


class GongsunliTeacher:
    def __init__(self):self.last_reason=''

    def decide(self,state,history):
        history.observe(state);h=get_ego(state);f=state['req_pb'];hp=h.hp/max(1,h.max_hp);frame=int(f.frame_no)
        raw=np.asarray(state['legal_action']);buttons=raw[:12];targets=raw[76:].reshape(12,8)
        choices=base.units(state);enemy=next((u for u,j,k in choices if k=='hero'),None)
        ed=distance(h,enemy) if enemy else 1e9
        organs=[v for v in f.organ_list if v.camp!=h.camp and v.hp>0]
        own_wave=lambda t:any(s.camp==h.camp and s.hp>0 and distance(s,t)<8500 for s in f.soldier_list)
        def emit(reason,button,move=(8,8),aim=(8,8),target=0):
            self.last_reason=history.mode+'_'+reason;return masked_action(state,button,move=move,aim=aim,target=target)
        def move_to(goal,reason):
            if math.hypot(goal[0]-h.location.x,goal[1]-h.location.z)<900:return emit(reason+'_arrived',1)
            return emit(reason,2,move=point_direction(goal[0]-h.location.x,goal[1]-h.location.z))
        def safe_anchor():
            if history.anchor is None:return False
            ax,az=history.anchor
            return all(math.hypot(t.location.x-ax,t.location.z-az)>8000 for t in organs) and (not enemy or math.hypot(enemy.location.x-ax,enemy.location.z-az)>3500)
        if h.hp<=0:return emit('dead',1)
        if history.mode=='recover':
            goal=history.goal;back=point_direction(goal[0]-h.location.x,goal[1]-h.location.z)
            if history.anchor and buttons[4] and safe_anchor():
                ax,az=history.anchor
                if math.hypot(ax-goal[0],az-goal[1])+1000<math.hypot(h.location.x-goal[0],h.location.z-goal[1]):return emit('return_toward_recovery',4)
            if hp<.72 and buttons[7]:return emit('heal_then_continue',7)
            if enemy and ed<6000 and hp<.40 and buttons[8]:return emit('flash_escape',8,aim=back)
            if enemy and ed<4000 and buttons[6] and not base.umbrella_out(h):
                return emit('peel',6,aim=point_direction(enemy.location.x-h.location.x,enemy.location.z-h.location.z),target=1)
            if enemy and ed<6500 and buttons[5] and h.skill[1].cooldown==0:return emit('defensive_skill2',5)
            if enemy and ed<7000 and buttons[4] and not base.umbrella_out(h):return emit('escape_skill1',4,aim=back,target=1)
            return move_to(goal,'committed_'+history.recovery_goal)
        if hp<.78 and buttons[7]:return emit('heal',7)
        # Never continue an unprotected tower dive for the sake of a combo.
        danger_tower=next((t for t in organs if distance(h,t)<7800 and not own_wave(t)),None)
        if danger_tower:
            if history.anchor and safe_anchor() and buttons[4]:return emit('abort_tower_return',4)
            sign=1 if int(h.camp)==1 else -1
            return move_to((danger_tower.location.x-sign*8500,danger_tower.location.z-sign*8500),'leave_uncovered_tower')
        if history.anchor and base.umbrella_out(h):
            elapsed=frame-history.cast_frame
            if buttons[4] and safe_anchor() and (history.recent_taken>.12 or hp<.60 or history.autos_after_skill2>=1 or elapsed>=42):
                return emit('combo_finish_or_abort',4)
            if history.mode=='duel' and enemy:
                if history.anchor_autos>=1 and not history.anchor_skill2 and buttons[5] and ed<6500 and frame-history.last_auto_frame>=3:
                    return emit('combo_skill2',5)
                if buttons[3] and targets[3,1] and ed<h.atk_range+250:return emit('combo_auto',3,target=1)
                if frame-history.last_auto_frame<=3:return emit('preserve_auto',1)
                if ed>h.atk_range and elapsed<30:return move_to(history.goal,'combo_close')
            if buttons[4] and safe_anchor() and elapsed>=27:return emit('return_after_target_change',4)
        if history.mode=='duel' and enemy:
            aim=point_direction(enemy.location.x-h.location.x,enemy.location.z-h.location.z)
            if ed<3500 and buttons[6] and not base.umbrella_out(h):return emit('close_range_control',6,aim=aim,target=1)
            if buttons[3] and targets[3,1] and ed<h.atk_range+200:
                # Start a trade with an actual auto when already in range.
                return emit('attack_hero',3,target=1)
            if buttons[4] and not base.umbrella_out(h) and ed<11000 and frame-history.last_auto_frame>=3:
                dx,dz=enemy.location.x-h.location.x,enemy.location.z-h.location.z
                vx,vz=(dx+.6*dz,dz-.6*dx) if ed>5500 else (dz,-dx)
                scale=max(1,math.hypot(vx,vz));landing=(h.location.x+4500*vx/scale,h.location.z+4500*vz/scale)
                if all(math.hypot(t.location.x-landing[0],t.location.z-landing[1])>8000 for t in organs):
                    return emit('engage_skill1',4,aim=point_direction(vx,vz),target=1)
            if buttons[5] and ed<6000 and h.skill[1].cooldown==0 and frame-history.last_auto_frame>=3:return emit('combat_skill2',5)
            if ed>h.atk_range-500:return move_to(history.goal,'seek_opponent')
            if frame-history.last_auto_frame<=3:return emit('preserve_auto',1)
            # A continuous, camp-relative sidestep rather than toggling chase
            # and retreat at the same distance threshold.
            dx,dz=enemy.location.x-h.location.x,enemy.location.z-h.location.z
            if abs(h.location.x-h.location.z)>9000:vx,vz=h.location.z-h.location.x,h.location.x-h.location.z
            else:vx,vz=dz,-dx
            return emit('combat_sidestep',2,move=point_direction(vx,vz))
        if history.mode=='clear':
            unit=next(((u,j) for u,j,k in choices if k=='soldier' and int(u.runtime_id)==history.target_id),None)
            if unit:
                u,slot=unit
                if buttons[3] and targets[3,slot] and distance(h,u)<h.atk_range+200:return emit('attack_committed_minion',3,target=slot)
                nearby=sum(k=='soldier' and distance(h,u)<5500 for u,j,k in choices)
                if nearby>=2 and buttons[5] and not base.umbrella_out(h):return emit('wave_skill2',5)
                if distance(h,u)>h.atk_range-500:return move_to(history.goal,'approach_wave')
                return emit('wait_auto_cooldown',1)
        organ=next((t for t in organs if int(t.runtime_id)==history.target_id),None)
        if organ and own_wave(organ) and buttons[3] and targets[3,7] and distance(h,organ)<h.atk_range+200:
            return emit('attack_structure',3,target=7)
        return move_to(history.goal,'follow_push_goal')


def potential(state,history):
    """Bounded potential on the augmented public state, not a skill-count bonus."""
    h=get_ego(state)
    if h.hp<=0:return 0.
    d=math.hypot(h.location.x-history.goal[0],h.location.z-history.goal[1])
    desired=0 if history.mode=='recover' else max(0,float(h.atk_range)-500)
    return -min(1.,max(0.,d-desired)/30000)
