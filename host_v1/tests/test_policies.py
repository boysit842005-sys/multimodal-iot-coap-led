"""Policies fcfs / fusion / priority, and consumption of a held gesture."""
import pytest
from arbitration import Arbitrator
from test_arbitration import arb, event, finish


def hold(a, t, action='OFF', device=1, confidence=.90, active=True):
    state = dict(event_kind='gesture_state', source='gesture', active=active,
                 observed_monotonic_ms=t, command_id=f'hold-{t}')
    if active:
        state.update(device_id=device, action=action, confidence=confidence,
                     confirmed_monotonic_ms=t)
    return a.update_gesture_state(state, t)


def conflict(a, voice=.95, gesture=.90):
    a.submit(event('voice', 'ON', confidence=voice), 1000)
    a.submit(event('gesture', 'OFF', confidence=gesture), 1000)
    return finish(a)[0]


# ---- priority ---------------------------------------------------------------
def test_priority_gesture_wins_conflict():
    out = conflict(arb(policy='priority'))
    assert (out['outcome'], out['action'], out['reason']) == ('ACCEPT', 'OFF', 'priority_gesture')
    assert out['priority_rule_applied'] and out['confidence'] == pytest.approx(.90)


def test_fusion_does_not_follow_gesture_in_same_case():
    out = conflict(arb())
    assert out['action'] != 'OFF' and not out['priority_rule_applied']


def test_priority_resolves_a_tie_that_fusion_leaves_ambiguous():
    assert conflict(arb(), .95, .95)['outcome'] == 'AMBIGUOUS'
    out = conflict(arb(policy='priority'), .95, .95)
    assert (out['outcome'], out['action']) == ('ACCEPT', 'OFF')


def test_priority_never_lowers_the_accept_bar():
    out = conflict(arb(policy='priority'), voice=.99, gesture=.70)  # accept threshold .80
    assert (out['outcome'], out['reason']) == ('AMBIGUOUS', 'priority_below_accept_threshold')
    assert out['action'] is None and not out['actuate']


def test_priority_agreement_still_adds_evidence():
    a = arb(policy='priority')
    a.submit(event('voice', 'ON'), 1000); a.submit(event('gesture', 'ON'), 1000)
    out = finish(a)[0]
    assert out['reason'] == 'evidence_accepted' and not out['priority_rule_applied']
    assert out['confidence'] == pytest.approx(.95**2 / (.95**2 + .05**2))


def test_priority_source_voice_is_configurable():
    out = conflict(arb(policy='priority', priority_source='voice'))
    assert (out['action'], out['reason']) == ('ON', 'priority_voice')


def test_single_source_behaves_like_fusion():
    a = arb(policy='priority'); a.submit(event('gesture', 'ON', confidence=.70), 1000)
    assert finish(a)[0]['reason'] == 'below_accept_threshold'


# ---- fcfs baseline ----------------------------------------------------------
def test_fcfs_decides_every_input_at_once_in_arrival_order():
    a = arb(policy='fcfs')
    first, status = a.submit(event('voice', 'ON', confidence=.65), 1000)
    second, _ = a.submit(event('gesture', 'OFF', stamp=1010), 1010)
    assert status == 'decided' and a.next_deadline_ms is None
    assert [(o['outcome'], o['action'], o['arbitration_wait_ms']) for o in first + second] == \
        [('ACCEPT', 'ON', 0.0), ('ACCEPT', 'OFF', 0.0)]
    assert first[0]['policy'] == 'fcfs' and first[0]['reason'] == 'fcfs_first_come'


def test_fcfs_has_no_refractory_and_still_skips_duplicates_and_noops():
    a = arb(policy='fcfs', initial_states={1: 'ON'})
    out, _ = a.submit(event('voice', 'ON'), 1000)
    assert out[0]['no_op'] and not out[0]['actuate']
    assert a.submit(event('voice', 'ON'), 1000)[1] == 'duplicate'
    assert a.submit(event('gesture', 'OFF', stamp=1100), 1100)[0][0]['actuate']


# ---- held gesture: one user action, one decision -----------------------------
def test_consumed_hold_cannot_vote_again():
    """Log 26/11 765-782 s: thumb-down decided OFF, hand kept up, voice ON lost."""
    a = arb(policy='priority')
    t = 1000
    a.submit(event('gesture', 'OFF', stamp=t, confidence=.94), t)
    while t < 1400:
        hold(a, t, 'OFF', confidence=.94); t += 100
    first = a.flush(1400)[0]
    assert (first['outcome'], first['action']) == ('ACCEPT', 'OFF')
    t = 1500
    while t <= 2000:
        hold(a, t, 'OFF', confidence=.94); t += 100      # hand still up
    a.submit(event('voice', 'ON', stamp=2000, confidence=.95), 2000)
    for t in (2100, 2200, 2300):
        hold(a, t, 'OFF', confidence=.94)
    second = a.flush(a.next_deadline_ms)[0]
    assert (second['outcome'], second['action']) == ('ACCEPT', 'ON')
    assert not second['held_gesture_used']


def test_fresh_hold_counts_and_wins_under_priority():
    a = arb(policy='priority')
    hold(a, 1000, 'OFF')
    a.submit(event('voice', 'ON', stamp=1050), 1050)
    hold(a, 1150, 'OFF'); hold(a, 1300, 'OFF')
    out = a.flush(a.next_deadline_ms)[0]
    assert out['held_gesture_used'] and (out['action'], out['reason']) == ('OFF', 'priority_gesture')


def test_new_hold_after_release_is_usable_again():
    a = arb(policy='priority', refractory_ms=0)
    a.submit(event('gesture', 'OFF', stamp=1000), 1000)
    hold(a, 1000); hold(a, 1200)
    a.flush(1400)                                     # consumes the first hold
    hold(a, 1500, active=False)                       # hand lowered
    hold(a, 2300, 'OFF'); hold(a, 2400, 'OFF')        # raised again 800 ms later
    a.submit(event('voice', 'ON', stamp=2450), 2450)
    hold(a, 2550, 'OFF'); hold(a, 2700, 'OFF')
    out = a.flush(a.next_deadline_ms)[0]
    assert out['held_gesture_used'] and out['action'] == 'OFF'


def test_score_flicker_does_not_revive_a_consumed_hold():
    """Log 26/11: the same gesture re-appeared 332-515 ms after a clear (hand still up)."""
    a = arb(policy='priority', refractory_ms=0)
    a.submit(event('gesture', 'OFF', stamp=1000), 1000)
    hold(a, 1000); hold(a, 1200)
    a.flush(1400)                                     # consumes the hold
    hold(a, 1500, active=False)                       # score dipped below 0.7
    hold(a, 1850, 'OFF'); hold(a, 1950, 'OFF')        # same gesture back after 350 ms
    a.submit(event('voice', 'ON', stamp=2000), 2000)
    hold(a, 2100, 'OFF'); hold(a, 2250, 'OFF')
    out = a.flush(a.next_deadline_ms)[0]
    assert not out['held_gesture_used'] and out['action'] == 'ON'


def test_heartbeat_gap_without_clear_is_also_a_flicker():
    a = arb(policy='priority', refractory_ms=0)
    a.submit(event('gesture', 'OFF', stamp=1000), 1000)
    hold(a, 1000); hold(a, 1200)
    a.flush(1400)                                     # consumes; heartbeats stop
    a.flush(1700)                                     # TTL (450 ms) expired, no clear sent
    hold(a, 1750, 'OFF'); hold(a, 1850, 'OFF')        # back 550 ms after last heartbeat
    a.submit(event('voice', 'ON', stamp=1900), 1900)
    hold(a, 2000, 'OFF'); hold(a, 2150, 'OFF')
    out = a.flush(a.next_deadline_ms)[0]
    assert not out['held_gesture_used'] and out['action'] == 'ON'


# ---- configuration ----------------------------------------------------------
def test_configuration_errors():
    with pytest.raises(ValueError, match='priority is removed'):
        Arbitrator(priority='gesture')
    with pytest.raises(ValueError):
        Arbitrator(policy='random')
    with pytest.raises(ValueError):
        Arbitrator(policy='priority', priority_source='camera')
