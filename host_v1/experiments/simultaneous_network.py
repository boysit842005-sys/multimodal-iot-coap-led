"""Two near-simultaneous commands through the real gateway + Cooja network.

Each trial replays, in real time, what voice.py and gesture.py emit when a user
says one command and makes one gesture whose STARTS are dt ms apart
(dt = gesture start - voice start; negative = gesture first). The events go
through main.py's own arbiter (build_arbitrator, same defaults) and GatewaySender
(same coalescing / expiry rules as main.py for each policy), so only the camera
and microphone are simulated; arbitration, HTTP, gateway, 6LoWPAN and the nodes
are real. After each trial the LEDs are read back with CoAP GET.

Trial kinds (the same variants are run under every policy: paired design)
  conflict  same device, voice and gesture ask opposite actions; the LED starts
            ON or OFF (4 variants: who says ON x initial state)
  agree     same device, same action; the LED starts in the other state
  cross     voice -> device d, gesture -> device d+1 at the same time

Timing (real recognizers): the gesture command arrives ~310 ms after the pose
starts (300 ms stable hold); the voice FINAL ~1710 ms after the utterance starts
(1000 ms speech + 700 ms endpointing). So dt = 0 means both actions start
together but arrive 1.4 s apart; dt = +1400 makes them ARRIVE together.

One run = one Cooja simulation (condition, seed). Repeat for >= 5 seeds and each
condition, then run compare_runs.py.

  python experiments/simultaneous_network.py --condition light --seed 1
  python experiments/simultaneous_network.py --condition congested --seed 1 --load-pps 10
  python experiments/simultaneous_network.py --condition light --seed 1 --local-only   # no network
"""
import argparse
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import random
import re
import time
import uuid
from common import DEFAULT_GATEWAY,RESULTS,host_args,median,write_csv
from command_seq import SequenceAllocator
from main import GatewaySender,build_arbitrator,now_ms

POLICIES=('fcfs','fusion','priority')
KINDS=('conflict','agree','cross')
FINAL=('executed','stale','node_rejected','gateway_rejected','unknown','expired_before_send',
       'superseded','not_queued','cancelled')

def other(action):return 'OFF' if action=='ON' else 'ON'
def next_device(d):return d%3+1

def variants(kind):
    """(voice action, initial LED state of the voice device)."""
    if kind=='conflict':return [('ON','OFF'),('ON','ON'),('OFF','ON'),('OFF','OFF')]
    return [('ON','OFF'),('OFF','ON')]

def build_trials(a):
    trials=[]
    for policy in a.policies:
        for kind in a.kinds:
            vs=variants(kind);n=a.repeats or len(vs)
            for dt in a.dt_ms:
                for r in range(n):
                    voice_action,initial=vs[r%len(vs)]
                    trials.append(dict(policy=policy,kind=kind,dt_ms=dt,rep=r,voice_action=voice_action,
                                       initial=initial,device=a.devices[r%len(a.devices)]))
    random.Random(a.seed).shuffle(trials)     # spreads slow drifts over all policies
    for i,t in enumerate(trials):t['order']=i
    return trials

def plan(spec):
    """Devices, actions and initial states of one trial."""
    v_dev=spec['device'];va=spec['voice_action']
    if spec['kind']=='conflict':
        g_dev,ga=v_dev,other(va);initial={v_dev:spec['initial']}
    elif spec['kind']=='agree':
        g_dev,ga=v_dev,va;initial={v_dev:other(va)}
    else:
        g_dev,ga=next_device(v_dev),va;initial={v_dev:other(va),g_dev:other(va)}
    return v_dev,va,g_dev,ga,initial

def timeline(trial_id,base,dt,v_dev,va,g_dev,ga,a):
    """(time_ms, order, kind, event) as voice.py / gesture.py would emit them."""
    v0=base+a.preroll_ms+max(0,-dt);g0=base+a.preroll_ms+max(0,dt)
    final=v0+a.speech_ms+a.endpoint_ms;confirm=g0+a.gesture_hold_ms
    end=max(final,confirm+a.hold_keep_ms)+1000;items=[];n=[0]
    def vstate(t,speaking):
        n[0]+=1;ev=dict(event_kind='voice_state',source='voice',command_id='%s-vs%03d'%(trial_id,n[0]),
                        speaking=speaking,observed_monotonic_ms=t)
        if speaking:ev['utterance_start_monotonic_ms']=v0
        items.append((t,1,'voice_state',ev))
    t=base
    while t<v0+100:vstate(t,False);t+=500            # idle heartbeat every 500 ms
    t=v0+100
    while t<final+10:vstate(t,True);t+=300            # speaking from the first active block
    items.append((final+10,2,'command',dict(source='voice',device_id=v_dev,action=va,confidence=a.voice_conf,
        sqi=a.voice_sqi,command_id=trial_id+'-v',recognized_monotonic_ms=final,utterance_start_monotonic_ms=v0)))
    t=final+11
    while t<end:vstate(t,False);t+=500               # idle again after the FINAL
    items.append((confirm+10,2,'command',dict(source='gesture',device_id=g_dev,action=ga,confidence=a.gesture_conf,
        command_id=trial_id+'-g',confirmed_monotonic_ms=confirm,capture_monotonic_ms=confirm,
        stable_hold_ms=float(a.gesture_hold_ms))))
    t=confirm;k=0
    while t<confirm+a.hold_keep_ms:                   # hand kept up: heartbeat every 150 ms
        k+=1;items.append((t,0,'gesture_state',dict(event_kind='gesture_state',source='gesture',active=True,
            command_id='%s-gs%03d'%(trial_id,k),device_id=g_dev,action=ga,confidence=a.gesture_conf,
            observed_monotonic_ms=t,confirmed_monotonic_ms=t)));t+=150
    items.append((t,0,'gesture_state',dict(event_kind='gesture_state',source='gesture',active=False,
        command_id='%s-gs-end'%trial_id,observed_monotonic_ms=t)))
    return v0,g0,sorted(items,key=lambda x:(x[0],x[1]))

class Trial:
    """One trial's arbiter + sender, wired exactly like main.live()."""
    def __init__(self,arb,sender):
        self.arb,self.sender=arb,sender;self.decisions=[];self.cmds={};self.inputs=[]

    def consume(self,rows):
        for row in rows:
            self.decisions.append(row)
            if row['outcome']!='ACCEPT' or not row['actuate'] or self.sender is None:continue
            status,previous=self.sender.submit(row)
            self.cmds[row['output_id']]=dict(command_id=row['output_id'],device_id=row['device_id'],
                action=row['action'],decided_ms=row['decided_ms'],status='queued' if status=='queued' else 'not_queued')
            if previous is not None:
                old=previous['command'];self.cmds[old['command_id']]['status']='superseded'
                self.arb.acknowledge(old['device_id'],old['command_id'],success=False)
            if status!='queued':self.arb.acknowledge(row['device_id'],row['output_id'],success=False)

    def poll(self):
        if self.sender is None:return
        for r in self.sender.drain():
            c=self.cmds.get(r['command_id'])
            if c is None:continue
            c.update(seq=r.get('seq'),queued_ms=r.get('queued_ms'),sent_ms=r.get('sent_ms',c.get('sent_ms')))
            if r['transport_status']=='sent':c['status']='sent';continue
            status=r['transport_status'];response=r.get('response') or {}
            applied=self.arb.acknowledge(r['device_id'],r['command_id'],success=status=='executed')
            state=response.get('state')
            if status=='stale' and applied and state in ('ON','OFF'):
                self.arb.set_device_state(r['device_id'],state)
            c.update(status=status,completed_ms=r['completed_ms'],http_code=r.get('http_code'),
                     coap_code=response.get('coap_code'),state=state,
                     coap_rtt_ms=response.get('coap_elapsed_ms'),retransmissions=response.get('retransmissions'),
                     node_lock_wait_ms=response.get('node_lock_wait_ms'),error=r.get('error') or response.get('error'))

    def pending(self):return [c for c in self.cmds.values() if c['status'] in ('queued','sent')]

    def drive(self,items):
        arb=self.arb;i=0
        while True:
            now=now_ms()
            while i<len(items) and items[i][0]<=now:
                _,_,kind,ev=items[i];i+=1;stamp=now_ms()
                if kind=='voice_state':arb.update_voice_state(ev,stamp)
                elif kind=='gesture_state':arb.update_gesture_state(ev,stamp)
                else:
                    rows,status=arb.submit(ev,stamp)
                    self.inputs.append(dict(source=ev['source'],device_id=ev['device_id'],action=ev['action'],
                                            status=status,received_ms=stamp));self.consume(rows)
                self.consume(arb.flush(stamp))
            self.consume(arb.flush(now_ms()));self.poll()
            deadline=arb.next_deadline_ms
            if i>=len(items) and deadline is None:return
            nxt=min(items[i][0] if i<len(items) else math.inf,deadline if deadline is not None else math.inf)
            time.sleep(max(0.0,min(.005,(nxt-now_ms())/1000)))

def wait_results(sender,ids,timeout_s):
    """Final transport status of the given command ids from a sender."""
    out={};end=time.monotonic()+timeout_s
    while time.monotonic()<end and len(out)<len(ids):
        for r in sender.drain():
            if r['command_id'] in ids and r['transport_status']!='sent':out[r['command_id']]=r
        time.sleep(.01)
    return out

def set_states(setup,states,timeout_s,trial_id):
    """Put the LEDs in a known initial state (before the trial clock starts)."""
    if setup is None:return True,{}
    info={}
    for attempt in (1,2):
        todo={d:s for d,s in states.items() if info.get(d)!='executed'}
        if not todo:break
        ids={}
        for d,s in todo.items():
            cid='%s-init%d-%d'%(trial_id,attempt,d);ids[cid]=d
            setup.submit(dict(output_id=cid,device_id=d,action=s,decided_ms=now_ms()))
        for cid,r in wait_results(setup,set(ids),timeout_s).items():info[ids[cid]]=r['transport_status']
    return all(info.get(d)=='executed' for d in states),info

def trial_metrics(spec,v_dev,va,g_dev,ga,initial,trial,final,first_start):
    cmds=sorted(trial.cmds.values(),key=lambda c:c.get('completed_ms') or math.inf)
    sent=[c for c in cmds if c.get('sent_ms') is not None]
    done=[c for c in cmds if c['status']=='executed']
    intended=dict(initial)
    for d in sorted(trial.decisions,key=lambda d:d['decided_ms']):
        if d['outcome']=='ACCEPT':intended[d['device_id']]=d['action']
    flips=0
    for dev in intended:
        state=initial[dev]
        for c in done:
            if c['device_id']==dev and c['action']!=state:flips+=1;state=c['action']
    commanded={v_dev:va,g_dev:ga}
    last={}
    for c in done:last[c['device_id']]=c
    known=all(final.get(d) in ('ON','OFF') for d in intended)
    # Conflict: whose command the arbiter carried out last on that device. Taken
    # from the decisions, not the LED: after AMBIGUOUS/REJECT the LED keeps its
    # initial state, which always equals one side's request. 'none' = no ACCEPT.
    winner=None
    if spec['kind']=='conflict':
        accepts=[d for d in sorted(trial.decisions,key=lambda d:d['decided_ms'])
                 if d['outcome']=='ACCEPT' and d['device_id']==v_dev]
        winner='none' if not accepts else 'gesture' if accepts[-1]['action']==ga else 'voice'
    count=lambda s:sum(c['status']==s for c in cmds)
    outcomes=[d['outcome'] for d in trial.decisions]
    return dict(decisions_n=len(outcomes),accept_n=outcomes.count('ACCEPT'),ambiguous_n=outcomes.count('AMBIGUOUS'),
        reject_n=outcomes.count('REJECT'),no_op_n=sum(bool(d.get('no_op')) for d in trial.decisions),
        reasons=[d['reason'] for d in trial.decisions],commands_sent=len(sent),executed_n=len(done),
        stale_n=count('stale'),unknown_n=count('unknown'),expired_n=count('expired_before_send'),
        superseded_n=count('superseded'),rejected_n=count('node_rejected')+count('gateway_rejected'),flips=flips,
        intended={str(k):v for k,v in intended.items()},final={str(k):v for k,v in final.items()},
        final_known=known,final_matches_intent=known and all(final[d]==intended[d] for d in intended),
        winner=winner,commanded_ok=(known and all(final.get(d)==a for d,a in commanded.items()))
                                    if spec['kind']!='conflict' else None,
        e2e_ms=(max(c['completed_ms'] for c in last.values())-first_start) if last else None,
        decision_to_ack_ms=[c['completed_ms']-c['decided_ms'] for c in done],
        queue_wait_ms=[c['sent_ms']-c['queued_ms'] for c in sent if c.get('queued_ms') is not None],
        coap_rtt_ms=[c['coap_rtt_ms'] for c in done if c.get('coap_rtt_ms') is not None],
        retransmissions=[c['retransmissions'] for c in sent if c.get('retransmissions') is not None],
        node_lock_wait_ms=[c['node_lock_wait_ms'] for c in sent if c.get('node_lock_wait_ms') is not None],
        arbitration_wait_ms=[d['arbitration_wait_ms'] for d in trial.decisions])

def rate(rows,key):
    x=[r[key] for r in rows if r.get(key) is not None]
    return sum(bool(v) for v in x)/len(x) if x else None

def mean(values):
    x=[v for v in values if v is not None]
    return sum(x)/len(x) if x else None

def cell_metrics(rows):
    """Metrics of a set of trials (one cell of the design, one seed)."""
    rows=[r for r in rows if r.get('init_ok',True)]
    sent=sum(r['commands_sent'] for r in rows);done=sum(r['executed_n'] for r in rows)
    flat=lambda k:[v for r in rows for v in r[k]]
    conflict=[r for r in rows if r['kind']=='conflict']
    return dict(n=len(rows),
        accept_rate=mean([r['accept_n']>0 for r in rows]),ambiguous_rate=mean([r['ambiguous_n']>0 for r in rows]),
        decisions_mean=mean([r['decisions_n'] for r in rows]),commands_sent_mean=mean([r['commands_sent'] for r in rows]),
        flips_mean=mean([r['flips'] for r in rows]),command_pdr=done/sent if sent else None,
        unknown_n=sum(r['unknown_n'] for r in rows),stale_n=sum(r['stale_n'] for r in rows),
        expired_n=sum(r['expired_n'] for r in rows),superseded_n=sum(r['superseded_n'] for r in rows),
        final_matches_intent_rate=rate(rows,'final_matches_intent'),
        winner_gesture_rate=mean([r['winner']=='gesture' for r in conflict]) if conflict else None,
        winner_voice_rate=mean([r['winner']=='voice' for r in conflict]) if conflict else None,
        no_winner_rate=mean([r['winner']=='none' for r in conflict]) if conflict else None,
        commanded_ok_rate=rate(rows,'commanded_ok'),
        e2e_ms_median=median([r['e2e_ms'] for r in rows]),
        decision_to_ack_ms_median=median(flat('decision_to_ack_ms')),coap_rtt_ms_median=median(flat('coap_rtt_ms')),
        retransmissions_mean=mean(flat('retransmissions')),node_lock_wait_ms_median=median(flat('node_lock_wait_ms')),
        queue_wait_ms_median=median(flat('queue_wait_ms')),arbitration_wait_ms_median=median(flat('arbitration_wait_ms')))

def label(value):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,40}',value):
        raise argparse.ArgumentTypeError('use letters, digits, "_" and "-" only (it is part of file names)')
    return value

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--condition',type=label,required=True,help='e.g. light, congested')
    p.add_argument('--seed',type=int,required=True,help='Cooja random seed of this run (also shuffles the trials)')
    p.add_argument('--gateway-url',default=DEFAULT_GATEWAY)
    p.add_argument('--policies',nargs='+',choices=POLICIES,default=list(POLICIES))
    p.add_argument('--kinds',nargs='+',choices=KINDS,default=list(KINDS))
    p.add_argument('--dt-ms',type=float,nargs='+',default=[-300,0,300,800,1400],
                   help='gesture start - voice start (ms)')
    p.add_argument('--repeats',type=int,default=None,help='trials per (policy, kind, dt); default: one per variant')
    p.add_argument('--devices',type=int,nargs='+',choices=(1,2,3),default=[1],help='voice device, rotated per trial')
    p.add_argument('--voice-conf',type=float,default=.95);p.add_argument('--voice-sqi',type=float,default=1.0)
    p.add_argument('--gesture-conf',type=float,default=.90)
    p.add_argument('--speech-ms',type=float,default=1000);p.add_argument('--endpoint-ms',type=float,default=700)
    p.add_argument('--gesture-hold-ms',type=float,default=300);p.add_argument('--hold-keep-ms',type=float,default=600,
                   help='how long the hand stays up after the gesture is recognized')
    p.add_argument('--preroll-ms',type=float,default=1000,help='idle voice heartbeats before the first action')
    p.add_argument('--settle-ms',type=float,default=300);p.add_argument('--gap-ms',type=float,default=500)
    p.add_argument('--load-pps',type=float,default=0,help='declared load_gen.py rate (metadata only)')
    p.add_argument('--local-only',action='store_true',help='arbitration only, no gateway (dry run)')
    p.add_argument('--out',type=Path,default=RESULTS/'simultaneous')
    p.add_argument('--main-args',nargs=argparse.REMAINDER,default=[],help='main.py options (must be last)')
    a=p.parse_args(argv)
    if a.repeats is not None and a.repeats<1:p.error('--repeats must be >= 1')
    margs=host_args(['--modality','both','--gateway-url',a.gateway_url,*a.main_args])
    seqs=SequenceAllocator();setup=None;health=None
    if not a.local_only:
        setup=GatewaySender(a.gateway_url,[1,2,3],margs.gateway_timeout,None,seq_allocator=seqs,coalesce=False)
        health=setup.check_health();setup.start()
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_'+a.condition+'_seed%d'%a.seed
    out=a.out/run_id;out.mkdir(parents=True)
    trials=build_trials(a)
    meta=dict(kind='simultaneous',condition=a.condition,seed=a.seed,run_id=run_id,local_only=a.local_only,
              arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
              main_arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(margs).items()},
              health=health,trials=len(trials),utc=datetime.now(timezone.utc).isoformat(),
              note='Camera/microphone simulated with real recognizer timing; arbiter, gateway and network are real. '
                   'Host and VM/Cooja clocks are never subtracted.')
    (out/'condition.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('Run',run_id,'|',len(trials),'trials | policies',a.policies,'| kinds',a.kinds,'| dt',a.dt_ms,flush=True)
    rows=[];timeout_s=margs.gateway_timeout+2
    try:
        with (out/'trials.jsonl').open('w',encoding='utf-8') as log:
            for spec in trials:
                trial_id='t%04d-%s'%(spec['order'],uuid.uuid4().hex[:6])
                v_dev,va,g_dev,ga,initial=plan(spec)
                init_ok,init_info=set_states(setup,initial,timeout_s,trial_id)
                margs.policy=spec['policy'];arb=build_arbitrator(margs)
                for d,s in initial.items():arb.set_device_state(d,s)
                coalesce=not margs.no_coalesce and spec['policy']!='fcfs'
                sender=None
                if not a.local_only:
                    sender=GatewaySender(a.gateway_url,[1,2,3],margs.gateway_timeout,
                        margs.command_max_age_ms if coalesce else None,seq_allocator=seqs,coalesce=coalesce)
                    sender.start()
                trial=Trial(arb,sender)
                base=now_ms()+20
                v0,g0,items=timeline(trial_id,base,spec['dt_ms'],v_dev,va,g_dev,ga,a)
                trial.drive(items)
                end=time.monotonic()+timeout_s
                while trial.pending() and time.monotonic()<end:
                    trial.poll();time.sleep(.01)
                if sender is not None:
                    cancelled,_=sender.close()
                    for item in cancelled:trial.cmds[item['command']['command_id']]['status']='cancelled'
                    trial.poll()
                final={};source='intended'
                if setup is None:
                    final={d:s for d,s in initial.items()}
                    for d in sorted(trial.decisions,key=lambda d:d['decided_ms']):
                        if d['outcome']=='ACCEPT':final[d['device_id']]=d['action']
                else:
                    time.sleep(a.settle_ms/1000)
                    try:
                        states=setup.fetch_states(timeout=timeout_s+10);source='coap_get'
                        final={d:states.get(d) for d in initial}
                    except (OSError,ValueError):
                        source='last_response'
                    for d in initial:      # a node that did not answer the GET: last reported state
                        if final.get(d) is None:
                            reports=[c for c in trial.cmds.values() if c['device_id']==d and c.get('state')]
                            if reports:final[d]=max(reports,key=lambda c:c['completed_ms'])['state']
                first=min(v0,g0)
                row=dict(spec,trial_id=trial_id,condition=a.condition,seed=a.seed,run_id=run_id,
                         voice_device=v_dev,voice_action=va,gesture_device=g_dev,gesture_action=ga,
                         initial={str(k):v for k,v in initial.items()},init_ok=init_ok,init_info=init_info,
                         final_source=source,
                         **trial_metrics(spec,v_dev,va,g_dev,ga,initial,trial,final,first),
                         inputs=trial.inputs,commands=list(trial.cmds.values()),
                         decision_log=[dict(output_id=d['output_id'],outcome=d['outcome'],device_id=d['device_id'],
                             action=d['action'],reason=d['reason'],actuate=d['actuate'],no_op=d['no_op'],
                             decided_rel_ms=d['decided_ms']-first,arbitration_wait_ms=d['arbitration_wait_ms'],
                             input_ids=d['input_ids']) for d in trial.decisions])
                log.write(json.dumps(row)+'\n');log.flush();rows.append(row)
                print('%3d/%d %-8s %-8s dt=%+5.0f init=%s -> decisions=%s sent=%d final=%s %s'%(
                    spec['order']+1,len(trials),spec['policy'],spec['kind'],spec['dt_ms'],row['initial'],
                    [x['outcome'][0]+(':'+x['action'] if x['action'] else '') for x in row['decision_log']],
                    row['commands_sent'],row['final'],'' if init_ok else 'INIT FAILED'),flush=True)
                time.sleep(a.gap_ms/1000)
    except KeyboardInterrupt:print('Stopped; completed trials are kept.')
    finally:
        if setup is not None:setup.close()
    flat_keys=['order','trial_id','policy','kind','dt_ms','rep','device','voice_device','voice_action',
               'gesture_device','gesture_action','initial','init_ok','decisions_n','accept_n','ambiguous_n',
               'reject_n','no_op_n','reasons','commands_sent','executed_n','stale_n','unknown_n','expired_n',
               'superseded_n','rejected_n','flips','intended','final','final_source','final_matches_intent',
               'winner','commanded_ok','e2e_ms']
    write_csv(out/'trials.csv',[{k:json.dumps(r[k]) if isinstance(r[k],(dict,list)) else r[k] for k in flat_keys}
                                for r in rows],flat_keys)
    cells=[]
    for policy in a.policies:
        for kind in a.kinds:
            for dt in a.dt_ms+[None]:
                sel=[r for r in rows if r['policy']==policy and r['kind']==kind and (dt is None or r['dt_ms']==dt)]
                if sel:cells.append(dict(policy=policy,kind=kind,dt_ms='all' if dt is None else dt,**cell_metrics(sel)))
    write_csv(out/'summary.csv',cells,list(cells[0]) if cells else None)
    (out/'summary.json').write_text(json.dumps(dict(meta,cells=cells),indent=2),encoding='utf-8')
    bad=sum(not r['init_ok'] for r in rows)
    print('Done:',len(rows),'trials',('(%d with failed initial state, excluded from metrics)'%bad) if bad else '')
    print('Results:',out)
    return out
if __name__=='__main__':main()
