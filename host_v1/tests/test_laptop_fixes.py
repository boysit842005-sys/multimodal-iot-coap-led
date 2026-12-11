"""Tests for the L1/L6 fixes (refractory semantics, removed dead parameter)."""
import pytest
from arbitration import Arbitrator
from test_arbitration import arb, event, finish


def test_opposite_action_inside_refractory_is_kept_not_dropped():
    a = arb()
    a.submit(event('voice', 'ON'), 1000)
    first = finish(a)[0]                     # decided at 1400, refractory until 1900
    assert first['action'] == 'ON'
    ready, status = a.submit(event('gesture', 'OFF', stamp=1600, command_id='g'), 1600)
    assert status == 'buffered'              # was 'refractory' (silently dropped)
    second = finish(a)[0]
    assert second['action'] == 'OFF'
    assert second['decided_ms'] - first['decided_ms'] >= 500   # spacing invariant kept


def test_same_action_repeat_inside_refractory_is_dropped():
    a = arb()
    a.submit(event('voice', 'ON'), 1000)
    finish(a)
    # Same action from the OTHER modality is an echo of the decided intent.
    assert a.submit(event('gesture', 'ON', stamp=1600, command_id='g'), 1600)[1] == 'refractory'
    assert a.submit(event('voice', 'ON', stamp=1700, command_id='v2'), 1700)[1] == 'refractory'


def test_conflict_decision_blocks_both_actions_for_refractory():
    a = arb()
    a.submit(event('voice', 'ON'), 1000)
    a.submit(event('gesture', 'OFF'), 1000)
    assert finish(a)[0]['outcome'] == 'AMBIGUOUS'
    assert a.submit(event('voice', 'OFF', stamp=1500, command_id='x'), 1500)[1] == 'refractory'
    assert a.submit(event('voice', 'ON', stamp=1501, command_id='y'), 1501)[1] == 'refractory'


def test_refractory_ends_at_boundary_for_same_action():
    a = arb()
    a.submit(event('voice', 'ON'), 1000)
    finish(a)                                 # cooldown until 1900
    assert a.submit(event('voice', 'ON', stamp=1900, command_id='late'), 1900)[1] == 'buffered'


def test_removed_dead_parameter_is_rejected():
    with pytest.raises(TypeError):
        Arbitrator(held_conflict_guard=True)
    out = arb().flush(0)
    assert out == []


def test_output_has_no_dead_field():
    a = arb()
    a.submit(event(), 1000)
    assert 'held_constraint_active' not in finish(a)[0]
