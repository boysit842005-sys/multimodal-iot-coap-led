"""main.py live loop end to end, with scripted recognizers instead of voice.py
and gesture.py (same JSON lines, real timing, real subprocess pipes).

At t0 the user starts a thumb-down (device 1 OFF) AND says "light one on".
Expected with the default policy (priority, gesture): ONE decision, OFF,
built from both inputs; the held hand afterwards adds nothing.
"""
import json
import sys
import textwrap
import time

import main

VOICE = textwrap.dedent('''
    import json, os, time
    t0 = float(os.environ['FAKE_T0'])
    now = lambda: time.monotonic_ns() / 1e6
    def state(speaking, start=None):
        t = now()
        print(json.dumps(dict(event_kind='voice_state', source='voice', command_id='vs-%f' % t,
                              speaking=speaking, observed_monotonic_ms=t,
                              utterance_start_monotonic_ms=start)), flush=True)
    while now() < t0 + 100:
        state(False); time.sleep(0.25)
    while now() < t0 + 1700:                  # 1.0 s of speech + 0.7 s endpointing
        state(True, t0); time.sleep(0.25)
    print(json.dumps(dict(source='voice', command_id='voice-fake-1', text='light one on',
                          device_id=1, action='ON', confidence=0.95, sqi=1.0,
                          recognized_monotonic_ms=now(), utterance_start_monotonic_ms=t0)), flush=True)
    state(False)                              # idle only after the FINAL
    while now() < t0 + 4500:
        time.sleep(0.25); state(False)
''')

GESTURE = textwrap.dedent('''
    import json, os, time
    t0 = float(os.environ['FAKE_T0'])
    now = lambda: time.monotonic_ns() / 1e6
    while now() < t0 + 300:                   # pose held 300 ms -> command
        time.sleep(0.005)
    t = now()
    print(json.dumps(dict(source='gesture', command_id='gesture-fake-1', gesture='Thumb_Down',
                          device_id=1, action='OFF', confidence=0.94, capture_monotonic_ms=t0 + 300,
                          stable_hold_ms=300.0, confirmed_monotonic_ms=t)), flush=True)
    n = 0
    while now() < t0 + 2600:                  # hand kept up, heartbeats every 150 ms
        t = now(); n += 1
        print(json.dumps(dict(event_kind='gesture_state', source='gesture', active=True,
                              command_id='hold-%d' % n, observed_monotonic_ms=t, device_id=1,
                              action='OFF', confidence=0.92, confirmed_monotonic_ms=t)), flush=True)
        time.sleep(0.15)
    print(json.dumps(dict(event_kind='gesture_state', source='gesture', active=False,
                          command_id='hold-end', observed_monotonic_ms=now())), flush=True)
    while now() < t0 + 5000:
        time.sleep(0.1)
''')


def test_live_loop_merges_simultaneous_gesture_and_speech(tmp_path, monkeypatch, capsys):
    host = tmp_path / 'host'
    host.mkdir()
    (host / 'voice.py').write_text(VOICE, encoding='utf-8')
    (host / 'gesture.py').write_text(GESTURE, encoding='utf-8')
    monkeypatch.setattr(main, 'ROOT', host)
    monkeypatch.setenv('FAKE_T0', str(time.monotonic_ns() / 1e6 + 2500))   # after start-up
    monkeypatch.setattr(sys, 'argv', ['main.py', '--local-only', '--results-dir', str(tmp_path / 'results')])
    main.main()                                # returns when a scripted recognizer exits

    log = next((tmp_path / 'results').glob('arbitration_*/events.jsonl'))
    rows = [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()]
    decisions = [r for r in rows if r['kind'] == 'decision']
    assert len(decisions) == 1, decisions
    d = decisions[0]
    assert (d['outcome'], d['action'], d['reason']) == ('ACCEPT', 'OFF', 'priority_gesture')
    assert sorted(d['origin_input_ids']) == ['gesture-fake-1', 'voice-fake-1']
    assert not d['held_gesture_used']                 # the gesture's own command was used
    inputs = [r for r in rows if r['kind'] == 'input']
    assert [r['status'] for r in inputs] == ['buffered', 'buffered']
    assert any(r['kind'] == 'voice_state' for r in rows)
    settings = json.loads((log.parent / 'settings.json').read_text(encoding='utf-8'))
    assert settings['policy'] == 'priority' and settings['sources'] == ['voice', 'gesture']
