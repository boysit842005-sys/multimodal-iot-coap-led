"""Run: python -m pytest -q. pytest and hypothesis are test-only dependencies."""
from itertools import permutations
import math
import pytest
from hypothesis import given, settings, strategies as st
from arbitration import Arbitrator


def event(source='voice', action='ON', stamp=1000., confidence=.95, device=1,
          command_id=None, **extra):
    field = 'confirmed_monotonic_ms' if source == 'gesture' else 'recognized_monotonic_ms'
    return dict(source=source, action=action, device_id=device,
                command_id=command_id or f'{source}-{device}-{stamp}-{action}',
                confidence=confidence, **{field: stamp}, **extra)


def arb(**kwargs):
    defaults = dict(latency_ms={'voice':0,'gesture':0},
                    lateness_ms={'voice':100,'gesture':100}, refractory_ms=500,
                    recency_logodds_per_ms=0)
    defaults.update(kwargs)
    return Arbitrator(**defaults)


def finish(a):
    return a.flush(a.next_deadline_ms)


def test_single_thresholds_and_timer():
    a=arb(); assert a.submit(event(),1000)==([], 'buffered')
    assert a.next_deadline_ms==1400
    assert a.flush(1399)==[]
    out=a.flush(1400)[0]
    assert (out['outcome'],out['action'],out['actuate'])==('ACCEPT','ON',True)
    assert out['confidence']==pytest.approx(.95)
    assert a.next_deadline_ms is None


def test_agreement_increases_confidence_without_multiplying_frames():
    a=arb()
    for i in range(20):
        a.submit(event(command_id=f'v{i}'),1000)
    a.submit(event('gesture'),1000)
    out=finish(a)[0]
    assert out['confidence']==pytest.approx(.95**2/(.95**2+.05**2))
    assert a.memory_usage['candidates']==0
    assert len(out['input_ids'])==2
    assert out['event_count']==21


def test_conflict_tie_is_ambiguous_not_priority():
    a=arb(); a.submit(event(),1000); a.submit(event('gesture','OFF'),1000)
    out=finish(a)[0]
    assert out['outcome']=='AMBIGUOUS'
    assert out['confidence']==pytest.approx(.5)
    assert out['action'] is None and not out['actuate']


def test_conflict_reliable_source_wins():
    a=arb(); a.submit(event(confidence=.99),1000)
    a.submit(event('gesture','OFF',confidence=.65),1000)
    out=finish(a)[0]
    assert out['outcome']=='ACCEPT' and out['action']=='ON'
    assert out['reason']=='conflict_resolved'


def test_weak_sqi_rejects_high_raw_confidence():
    a=arb(); a.submit(event(confidence=1,sqi=0),1000)
    out=finish(a)[0]
    assert out['outcome']=='REJECT' and out['confidence']==pytest.approx(.5)


def test_calibrator_changes_result():
    a=arb(calibrators={'voice':lambda c:.55})
    a.submit(event(confidence=.99),1000)
    assert finish(a)[0]['outcome']=='REJECT'


def test_below_reject_vs_ambiguous_band():
    for score, expected in [(.55,'REJECT'),(.7,'AMBIGUOUS'),(.95,'ACCEPT')]:
        a=arb(); a.submit(event(confidence=score),1000)
        assert finish(a)[0]['outcome']==expected


def test_cannot_early_commit_without_trusted_seals():
    a=arb(); a.submit(event(),1000)
    out,_=a.submit(event('gesture'),1000)
    assert not out and a.next_deadline_ms==1400


def test_safe_early_commit_and_final_contract():
    a=arb(); flags=dict(intent_id='i',final_for_intent=True)
    a.submit(event(**flags),1000)
    out,_=a.submit(event('gesture',**flags),1000)
    assert len(out)==1 and out[0]['early_commit']
    assert out[0]['arbitration_wait_ms']==0
    assert a.submit(event('gesture','OFF',command_id='amend',**flags),1000)[1]=='closed_intent'


def test_sealed_source_cannot_revise_before_other_source_arrives():
    a=arb(); a.submit(event(intent_id='i',final_for_intent=True),1000)
    assert a.submit(event(action='OFF',command_id='change',intent_id='i'),1000)[1]=='source_sealed'


def test_latency_alignment_and_residual_deadline():
    a=Arbitrator()
    a.submit(event('gesture',stamp=1300),1320)  # corrected 1000
    assert a.next_deadline_ms==2500
    a.submit(event(stamp=1700),1720)  # corrected 1000
    out=a.flush(2500)[0]
    assert out['event_start_ms']==1000
    assert len(out['input_ids'])==2


def test_late_after_commit_and_after_refractory():
    a=arb(); a.submit(event(),1000); finish(a)
    e=event('gesture',stamp=1000,command_id='late')
    assert a.submit(e,1450)[1]=='late_closed_window'
    # max_age valid, lateness exceeded, tombstone still prevents reopening.
    assert a.submit(e|{'command_id':'later'},1950)[1]=='late_closed_window'
    assert a.next_deadline_ms is None


def test_lateness_bound_and_exact_boundary():
    a=arb()
    assert a.submit(event(stamp=1000),1100)[1]=='buffered'
    b=arb()
    assert b.submit(event(stamp=1000),1100.01)[1]=='late_beyond_bound'
    assert b.memory_usage['pending']==0


def test_refractory_suppresses_new_intent_but_expires_at_boundary():
    a=arb(); a.submit(event(),1000); finish(a)  # decision 1400, cooldown until 1900
    assert a.submit(event(stamp=1500),1500)[1]=='refractory'
    assert a.submit(event(stamp=1900),1900)[1]=='buffered'
    assert finish(a)[0]['action']=='ON'


def test_intra_source_noise_does_not_blindly_overwrite():
    a=arb(); a.submit(event(confidence=.99),1000)
    a.submit(event(action='OFF',stamp=1050,confidence=.55),1050)
    out=finish(a)[0]
    assert out['outcome']=='ACCEPT' and out['action']=='ON'


def test_equal_internal_conflict_is_ambiguous():
    a=arb(); a.submit(event(),1000)
    a.submit(event(action='OFF',command_id='opposite'),1000)
    out=finish(a)[0]
    assert out['outcome']=='AMBIGUOUS'
    assert out['reason']=='within_source_conflict'


def test_duplicate_and_cache_capacity():
    a=arb(max_seen=3)
    e=event(); a.submit(e,1000)
    assert a.submit(e,1000)[1]=='duplicate'
    for i in range(100): a.submit(event(command_id=f'v{i}'),1000)
    assert a.memory_usage['seen']==3
    assert a.memory_usage['candidates']<=4
    assert a.memory_usage['pending']<=3


def test_clock_rollback_and_validation_are_atomic():
    a=arb(); a.submit(event(),1000)
    before=a.memory_usage.copy()
    with pytest.raises(ValueError): a.submit(event(confidence=math.nan),1100)
    # Bad input at 1100 must not advance the clock or change the cache.
    assert a.memory_usage==before
    a.flush(1001)
    with pytest.raises(ValueError): a.flush(1000)


@pytest.mark.parametrize('change',[
    dict(device_id=True),dict(device_id=4),dict(confidence=True),dict(confidence=math.inf),
    dict(source='x'),dict(action='TOGGLE'),dict(command_id='x'*129),dict(sqi=-.1),
    dict(final_for_intent=True),dict(recognized_monotonic_ms=math.nan),
])
def test_validation(change):
    a=arb()
    with pytest.raises(ValueError): a.submit(event()|change,1000)
    assert a.memory_usage['seen']==0


def test_expired_and_future():
    a=arb()
    with pytest.raises(ValueError): a.submit(event(stamp=0),2001)
    with pytest.raises(ValueError): a.submit(event(stamp=1002),1000)
    assert a.memory_usage['pending']==0


def test_pending_capacity_and_closed_intent_cap():
    a=arb(max_pending=1,max_closed_intents=2,refractory_ms=0)
    a.submit(event(),1000)
    assert a.submit(event(device=2),1000)[1]=='pending_capacity'
    finish(a)
    for i in range(5):
        t=2000+i*1000
        for source in ('voice','gesture'):
            a.submit(event(source,stamp=t,intent_id=str(i),final_for_intent=True),t)
    assert a.memory_usage['closed_intents']==2
    assert a.memory_usage['pending']==0


def test_noop_and_ack_dont_assume_success_or_accept_stale_ack():
    a=arb(initial_states={1:'ON'},refractory_ms=0)
    a.submit(event(),1000); out=finish(a)[0]
    assert out['no_op'] and not out['actuate']
    a.submit(event(action='OFF',stamp=2000),2000); off=finish(a)[0]
    assert off['actuate']
    a.submit(event(stamp=3000),3000); on=finish(a)[0]
    assert on['actuate']  # Old state was invalidated when OFF was issued.
    assert not a.acknowledge(1,off['output_id'],True)
    assert a.acknowledge(1,on['output_id'],True)


def test_cancel_tombstones_late_events():
    a=arb(); a.submit(event(),1000)
    assert len(a.cancel_pending())==1
    assert a.submit(event('gesture',command_id='late'),1050)[1]=='late_closed_window'
    assert a.flush(1500)==[]


def canonical(out):
    return (out['outcome'],out['action'],round(out['confidence'],12),tuple(out['input_ids']))


@settings(max_examples=150,deadline=None)
@given(st.lists(st.tuples(st.sampled_from(['voice','gesture']),st.sampled_from(['ON','OFF']),
                        st.floats(min_value=.5,max_value=1,allow_nan=False,allow_infinity=False)),min_size=1,max_size=6))
def test_permutation_invariant_same_event_time(items):
    events=[event(s,a,confidence=c,command_id=f'id{i}') for i,(s,a,c) in enumerate(items)]
    # All permutations for small samples; deterministic reverse/rotate for larger ones.
    orders=list(permutations(events)) if len(events)<=4 else [events,events[::-1],events[1:]+events[:1]]
    expected=None
    for order in orders:
        a=arb()
        for e in order: a.submit(e,1000)
        result=canonical(finish(a)[0])
        if expected is None: expected=result
        assert result==expected


@settings(max_examples=150,deadline=None)
@given(st.lists(st.tuples(st.integers(0,3000),st.sampled_from(['voice','gesture']),
                         st.sampled_from(['ON','OFF'])),min_size=1,max_size=80))
def test_no_two_decisions_inside_device_refractory(items):
    a=arb(); outputs=[]
    for i,(offset,s,action) in enumerate(sorted(items)):
        t=1000+offset
        ready,_=a.submit(event(s,action,stamp=t,command_id=f'e{i}'),t)
        outputs.extend(ready)
    if a.next_deadline_ms is not None: outputs.extend(finish(a))
    for left,right in zip(outputs,outputs[1:]):
        assert right['decided_ms']-left['decided_ms']>=500


@settings(max_examples=100,deadline=None)
@given(st.lists(st.integers(0,1500),min_size=1,max_size=80))
def test_one_output_for_same_explicit_intent(offsets):
    a=arb(); outputs=[]
    for i,offset in enumerate(sorted(offsets)):
        t=1000+offset
        ready,_=a.submit(event(stamp=t,command_id=f'e{i}',intent_id='one'),t)
        outputs.extend(ready)
    if a.next_deadline_ms is not None: outputs.extend(finish(a))
    assert len(outputs)<=1


def test_invalid_submit_does_not_swallow_due_group():
    a=arb(); a.submit(event(),1000)
    with pytest.raises(ValueError): a.submit(event(confidence=-1),1400)
    assert len(a.flush(1400))==1


def test_all_device_candidate_memory_is_bounded():
    a=arb(max_seen=8)
    for i in range(1000):
        a.submit(event('gesture' if i%2 else 'voice','ON' if i%3 else 'OFF',
                       device=1+i%3,command_id=str(i)),1000)
    assert a.memory_usage['candidates']<=12
    assert a.memory_usage['seen']==8
    assert a.memory_usage['pending']==3


def test_current_clock_and_negative_confidence_checks():
    a=arb()
    for bad in [True,math.nan,math.inf]:
        with pytest.raises(ValueError): a.flush(bad)
    with pytest.raises(ValueError): a.submit(event(confidence=-.01),1000)
    assert a.memory_usage['seen']==0


def test_bad_calibrator_is_atomic():
    a=arb(calibrators={'voice':lambda c:math.nan})
    with pytest.raises(ValueError): a.submit(event(),1000)
    assert a.next_deadline_ms is None
    a.flush(0)  # Invalid submit must not advance clock to 1000.


def test_one_seal_shrinks_deadline_but_does_not_early_commit():
    a=arb(lateness_ms={'voice':500,'gesture':100})
    out,_=a.submit(event(intent_id='i',final_for_intent=True),1000)
    assert not out and a.next_deadline_ms==1400
    assert not a.flush(1300)
    assert len(a.flush(1400))==1


def test_evicted_command_id_cannot_reopen_closed_event_window():
    a=arb(max_seen=1,refractory_ms=0)
    e=event(); a.submit(e,1000); finish(a)
    a.submit(event(device=2,stamp=1400,command_id='other'),1400)
    assert a.submit(e,1400)[1]=='late_closed_window'


def test_later_window_boundary_is_admissible_when_refractory_disabled():
    a=arb(refractory_ms=0); a.submit(event(),1000); finish(a)
    assert a.submit(event(stamp=1300,command_id='next'),1400)[1]=='buffered'


def test_static_priority_requires_explicit_migration():
    with pytest.raises(ValueError,match='priority is removed'):
        Arbitrator(priority='gesture')


def test_prior_cannot_generate_unobserved_action():
    a=arb(prior_on=.99)
    a.submit(event(action='OFF',confidence=.7),1000)
    out=finish(a)[0]
    assert out['outcome']=='AMBIGUOUS' and not out['actuate']
    assert out['reason']=='prior_without_support'


def test_prior_cannot_hide_evidence_decayed_to_zero():
    a=arb(prior_on=.99,recency_logodds_per_ms=10)
    a.submit(event(confidence=.95),1000)
    a.submit(event('gesture',stamp=1050,confidence=.5),1050)
    out=finish(a)[0]
    assert out['outcome']=='REJECT' and not out['actuate']
