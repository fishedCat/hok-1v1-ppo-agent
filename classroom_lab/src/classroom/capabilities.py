"""Count observed effects separately from attempted action buttons."""
import collections
import math


class CapabilityAudit:
    def __init__(self):
        self.counts=collections.Counter();self.events=[];self.pending_packs=[]

    def update(self,b,a,n,reason=''):
        button=int(a[0]);self.counts['button_'+str(button)]+=1
        moved=math.hypot(n['x']-b['x'],n['z']-b['z'])
        detail=None
        if button in (4,5,6):
            i=button-4;s,t=b['skills'][i],n['skills'][i]
            if s['config_id']!=t['config_id']:
                stage='first' if not b['out'] and n['out'] else 'return' if b['out'] and not n['out'] else 'changed'
                key='skill%d_%s'%(i+1,stage);self.counts[key]+=1
                detail={'kind':key,'config_before':s['config_id'],'config_after':t['config_id'],'movement':round(moved,1)}
            elif t['cooldown']>s['cooldown']+1000:
                key='skill%d_cast_without_new_umbrella'%(i+1);self.counts[key]+=1
                detail={'kind':key,'config_before':s['config_id'],'config_after':t['config_id'],'movement':round(moved,1)}
        if button==8 and n['skills'][5]['cooldown']>b['skills'][5]['cooldown']+1000:
            self.counts['chosen_skill_confirmed']+=1
            if n['skills'][5]['config_id']==80115 and moved>1500:self.counts['flash_displacement_confirmed']+=1
            detail={'kind':'chosen_skill','skill_id':n['skills'][5]['config_id'],'movement':round(moved,1)}
        removed={c['id'] for c in b['cakes']}-{c['id'] for c in n['cakes']}
        for c in b['cakes']:
            nearby=math.hypot(n['x']-c['x'],n['z']-c['z'])<c['radius']+800
            enemy_near=any(math.hypot(e['x']-c['x'],e['z']-c['z'])<c['radius']+800 for e in n['enemies'])
            if c['id'] in removed and nearby and not enemy_near and b['hp']>0:
                self.counts['pack_pickup_confirmed']+=1
                event={'kind':'pack_pickup','frame':n['frame'],'cake_id':c['id'],'hp_before':b['hp'],'max_hp':b['max_hp'],
                       'max_hp_observed':n['hp'],'heal_or_recall_during_window':button in (7,9),'window_end':n['frame']+75}
                self.events.append(event);self.pending_packs.append(event)
        for event in self.pending_packs[:]:
            event['max_hp_observed']=max(event['max_hp_observed'],n['hp'])
            event['heal_or_recall_during_window']|=button in (7,9)
            if n['frame']>=event['window_end'] or n['hp']<=0:
                event['observed_hp_gain']=event['max_hp_observed']-event['hp_before']
                event['window_complete']=True
                if event['observed_hp_gain']>0 and not event['heal_or_recall_during_window']:
                    self.counts['pack_followed_by_hp_gain_no_heal_or_recall']+=1
                self.pending_packs.remove(event)
        if detail:
            detail.update(frame=n['frame'],reason=reason,hp_before=b['hp'],hp_after=n['hp'])
            self.events.append(detail)

    def result(self):
        return {'counts':dict(self.counts),'events':self.events,
                'pack_evidence_note':'Visible pack disappeared near ego, no nearby enemy; HP is observed over 75 frames. Natural regen/damage may coexist; this is not a causal heal amount estimate.'}
