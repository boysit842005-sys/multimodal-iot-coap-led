"""Speech-aware waiting (A1, A5, A9), score cap (A2), own gesture score (A10),
priority fallback, and the voice.py activity tracker."""
import math
import pytest
from arbitration import Arbitrator
from voice import VoiceActivity

T0 = 10000.0


def make(policy='priority', sources=('voice', 'gesture'), **kw):
    kw.setdefault('accept_threshold', .75)
    return Arbitrator(window_ms=300, latency_ms={'voice': 700, 'gesture': 300},
                      lateness_ms={'voice': 4000, 'gesture': 450}, refractory_ms=500,
                      policy=policy, sources=sources, **kw)


def gesture(action='OFF', conf=.94, device=1, start=T0, cid='g1'):
    stamp = start + 300
    return stamp + 10, 'cmd', dict(source='gesture', device_id=device, action=action, confidence=conf,
                                   command_id=cid, confirmed_monotonic_ms=stamp,
                                   capture_monotonic_ms=stamp, stable_hold_ms=300.0)


def voice_timeline(action='ON', conf=.95, device=1, start=T0, speech_ms=1000, endpoint_ms=700, sqi=1.0):
    """voice.py output for one utterance: idle, speaking..., FINAL, idle."""
    final = start + speech_ms + endpoint_ms
    items, t = [], start - 1000
    while t < start + 100:
        items.append((t, 'vstate', dict(event_kind='voice_state', source='voice', speaking=False,
                                         command_id=f'vs{t}', observed_monotonic_ms=t)))
        t += 500
    t = start + 100
    while t < final + 10:
        items.append((t, 'vstate', dict(event_kind='voice_state', source='voice', speaking=True,
                                         command_id=f'vs{t}', observed_monotonic_ms=t,
                                         utterance_start_monotonic_ms=start)))
        t += 300
    items.append((final + 10, 'cmd', dict(source='voice', device_id=device, action=action,
                                          confidence=conf, sqi=sqi, command_id='v1',
                                          recognized_monotonic_ms=final,
                                          utterance_start_monotonic_ms=start)))
    t = final + 11
    while t < final + 3000:
        items.append((t, 'vstate', dict(event_kind='voice_state', source='voice', speaking=False,
                                         command_id=f'vs{t}', observed_monotonic_ms=t)))
        t += 500
    return items


def idle_voice(until=T0 + 3000):
    return [(t, 'vstate', dict(event_kind='voice_state', source='voice', speaking=False,
                               command_id=f'vs{t}', observed_monotonic_ms=t))
            for t in range(int(T0 - 1000), int(until), 500)]


def run(a, items):
    out = []
    for now, kind, ev in sorted(items, key=lambda x: x[0]):
        while a.next_deadline_ms is not None and a.next_deadline_ms <= now:
            out += a.flush(a.next_deadline_ms)
        if kind == 'vstate':
            a.update_voice_state(ev, now)
        elif kind == 'hold':
            a.update_gesture_state(ev, now)
        else:
            out += a.submit(ev, now)[0]
        out += a.flush(now)
    while a.next_deadline_ms is not None:
        out += a.flush(a.next_deadline_ms)
    return out


def sources_of(row):
    return sorted({i.split('-')[0][0] for i in row['input_ids']})


# ---- A1: a gesture and an utterance begun together are ONE decision --------
def test_simultaneous_conflict_is_one_decision_and_gesture_wins():
    out = run(make(), [gesture('OFF')] + voice_timeline('ON'))
    assert len(out) == 1
    assert (out[0]['action'], out[0]['reason'], sources_of(out[0])) == ('OFF', 'priority_gesture', ['g', 'v'])


def test_simultaneous_agreement_adds_evidence():
    out = run(make(), [gesture('ON', .95)] + voice_timeline('ON', .95))
    assert len(out) == 1 and out[0]['confidence'] == pytest.approx(.95**2 / (.95**2 + .05**2))


def test_simultaneous_conflict_under_fusion_is_ambiguous_not_two_commands():
    out = run(make('fusion'), [gesture('OFF', .95)] + voice_timeline('ON', .95))
    assert len(out) == 1 and out[0]['outcome'] == 'AMBIGUOUS'


def test_speech_started_later_is_a_separate_command():
    out = run(make(), [gesture('OFF')] + voice_timeline('ON', start=T0 + 1500))
    assert [(o['action'], sources_of(o)) for o in out] == [('OFF', ['g']), ('ON', ['v'])]


def test_held_hand_during_utterance_counts_once():
    holds = [(t, 'hold', dict(event_kind='gesture_state', source='gesture', active=True, device_id=1,
                              action='OFF', confidence=.9, command_id=f'h{t}', observed_monotonic_ms=t,
                              confirmed_monotonic_ms=t)) for t in range(int(T0 + 300), int(T0 + 2800), 150)]
    out = run(make(), voice_timeline('ON') + holds)
    assert len(out) == 1 and out[0]['held_gesture_used'] and out[0]['action'] == 'OFF'


# ---- A5/A9: no useless waiting ------------------------------------------------
def test_voice_only_is_decided_right_after_its_final():
    out = run(make(), voice_timeline('ON'))
    assert out[0]['action'] == 'ON' and out[0]['arbitration_wait_ms'] <= 5


def test_gesture_with_idle_voice_waits_only_for_a_speech_onset():
    out = run(make(), [gesture('ON', .9)] + idle_voice())
    # pose start T0, window 300, + 250 ms to see an utterance starting with it
    assert out[0]['decided_ms'] == pytest.approx(T0 + 550)


def test_disabled_voice_is_never_waited_for():
    a = make(sources=('gesture',))
    out = run(a, [gesture('ON', .9)])
    # the gesture cannot be revised inside its window: decided on arrival
    assert out[0]['decided_ms'] == pytest.approx(T0 + 310) and out[0]['arbitration_wait_ms'] == 0


def test_unknown_voice_state_falls_back_to_lateness_bound():
    out = run(make(), [gesture('ON', .9)])          # voice enabled, no heartbeats
    assert out[0]['decided_ms'] == pytest.approx(T0 + 300 + 4000)


def test_endless_speech_is_capped():
    busy = [(t, 'vstate', dict(event_kind='voice_state', source='voice', speaking=True,
                               command_id=f'vs{t}', observed_monotonic_ms=t,
                               utterance_start_monotonic_ms=T0 - 100))
            for t in range(int(T0), int(T0 + 6000), 300)]
    out = run(make(), [gesture('ON', .9)] + busy)
    assert out[0]['decided_ms'] == pytest.approx(T0 + 310 + 3000, abs=1)


# ---- event time ---------------------------------------------------------------
def test_event_times_are_action_starts():
    a = make()
    _, _, g = gesture(start=T0)
    ev_g = a._validate(g, T0 + 310)
    v = voice_timeline(start=T0)
    ev_v = a._validate(next(e for _, k, e in v if k == 'cmd'), T0 + 1710)
    assert ev_g.event_ms == pytest.approx(T0) and ev_v.event_ms == pytest.approx(T0)


def test_early_noise_start_is_clamped_not_dropped():
    a = make()
    ev = dict(source='voice', device_id=1, action='ON', confidence=.95, command_id='v',
              recognized_monotonic_ms=T0, utterance_start_monotonic_ms=T0 - 60000)
    assert a.submit(ev, T0 + 5)[1] == 'buffered'


# ---- A2 / A10 / fallback --------------------------------------------------------
def test_scores_are_capped():
    a = make()
    ev = a._validate(dict(source='voice', device_id=1, action='ON', confidence=1.0, sqi=1.0,
                          command_id='v', recognized_monotonic_ms=T0), T0)
    assert ev.strength == pytest.approx(math.log(.99 / .01))


def test_group_uses_the_gestures_own_score_not_a_later_heartbeat():
    holds = [(h, 'hold', dict(event_kind='gesture_state', source='gesture', active=True, device_id=1,
                              action='ON', confidence=.70, command_id=f'h{h}', observed_monotonic_ms=h,
                              confirmed_monotonic_ms=h)) for h in (T0 + 350, T0 + 450)]
    out = run(make('fusion'), [gesture('ON', .84)] + idle_voice() + holds)   # decided at T0+550
    assert len(out) == 1 and out[0]['decided_ms'] > T0 + 450
    assert out[0]['confidence'] == pytest.approx(.84) and not out[0]['held_gesture_used']


def test_priority_fallback_lets_fusion_decide_when_the_winner_is_unsure():
    items = [gesture('OFF', .65)] + voice_timeline('ON', .99)
    assert run(make(), items)[0]['outcome'] == 'AMBIGUOUS'
    out = run(make(priority_fallback=True), items)[0]
    assert (out['outcome'], out['action'], out['priority_rule_applied']) == ('ACCEPT', 'ON', False)


def test_invalid_sources_rejected():
    with pytest.raises(ValueError):
        Arbitrator(sources=())
    with pytest.raises(ValueError):
        Arbitrator(sources=('camera',))


# ---- voice.py activity tracker ---------------------------------------------------
def test_voice_activity_ignores_earlier_noise_burst():
    a = VoiceActivity()
    for t in (1100, 1200):
        a.active_block(t)
    for t in range(2100, 3001, 100):
        a.active_block(t)
    assert (a.first_ms, a.burst_start_ms, a.last_active_ms) == (1000, 2000, 3000)
    assert a.speaking(4900) and not a.speaking(5000)
    a.reset()
    assert not a.speaking(3001)
