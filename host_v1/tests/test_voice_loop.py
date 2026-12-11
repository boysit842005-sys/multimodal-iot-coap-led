"""voice.py main loop with a fake microphone and a fake Vosk (real AudioFrontend).

Timeline (100 ms blocks): 1.5 s quiet (calibration), noise blip, 0.4 s pause,
0.5 s loud "speech", then quiet until the fake Vosk finalizes "light two off".
"""
import json
import sys
import threading
import time
import types

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')

RATE, BLOCK = 16000, 1600
PLAN = ['quiet'] * 15 + ['loud'] + ['quiet'] * 5 + ['loud'] * 5 + ['quiet'] * 6 + ['final'] + ['quiet'] * 8
FINAL_INDEX = PLAN.index('final')


def block(kind, i):
    t = np.arange(BLOCK) / RATE
    noise = np.random.default_rng(i).normal(0, 0.0005, BLOCK)
    signal = 0.2 * np.sin(2 * np.pi * 300 * t) if kind == 'loud' else 0
    return (np.clip(noise + signal, -1, 1) * 32767).astype('<i2').tobytes()


class Stop(KeyboardInterrupt):
    pass


def test_voice_loop_timing_and_state_order(tmp_path, monkeypatch):
    callback_times, lines, done = [], [], threading.Event()

    class FakeStream:
        def __init__(self, callback, **kw):
            self.callback = callback

        def __enter__(self):
            def feed():
                for i, kind in enumerate(PLAN):
                    time.sleep(0.1)                      # the block ENDS now
                    callback_times.append((kind, time.monotonic_ns() / 1e6))
                    self.callback(block(kind, i), BLOCK, None, None)
                done.set()
            threading.Thread(target=feed, daemon=True).start()
            return self

        def __exit__(self, *a):
            return False

    class FakeRecognizer:
        def __init__(self, *a):
            self.n = 0
        def SetWords(self, v): pass
        def Reset(self): self.n = 0
        def AcceptWaveform(self, data):
            self.n += 1                                   # counts blocks after calibration
            return self.n == FINAL_INDEX - 15 + 1
        def Result(self):
            return json.dumps({'text': 'light two off', 'result': [{'conf': 0.97}] * 3})

    sd = types.ModuleType('sounddevice')
    sd.RawInputStream = FakeStream
    sd.check_input_settings = lambda **kw: None
    vosk = types.ModuleType('vosk')
    vosk.Model = lambda path: object()
    vosk.KaldiRecognizer = FakeRecognizer
    vosk.SetLogLevel = lambda level: None
    monkeypatch.setitem(sys.modules, 'sounddevice', sd)
    monkeypatch.setitem(sys.modules, 'vosk', vosk)
    import voice
    monkeypatch.setattr(voice, 'ROOT', tmp_path / 'host')
    (tmp_path / 'host').mkdir()

    stopped = []

    def capture(*args, **kw):
        text = ' '.join(str(a) for a in args)
        if text.startswith('{'):
            lines.append(json.loads(text))
        if not stopped and done.is_set() and time.monotonic_ns() / 1e6 - callback_times[-1][1] > 600:
            stopped.append(True)
            raise Stop()                                  # ends voice.main cleanly (once)
    monkeypatch.setattr(voice, 'print', capture, raising=False)
    monkeypatch.setattr(sys, 'argv', ['voice.py', '--model', str(tmp_path)])
    worker = threading.Thread(target=voice.main, daemon=True)
    worker.start()
    # Generous: the fake microphone feeds 41 blocks in real time (~4 s); on a busy
    # machine (antivirus, OneDrive sync) one full-suite run needed more than 15 s.
    worker.join(timeout=40)
    assert not worker.is_alive()

    commands = [i for i, e in enumerate(lines) if e.get('event_kind') is None]
    assert len(commands) == 1
    cmd = lines[commands[0]]
    loud = [t for k, t in callback_times if k == 'loud']
    speech_start = loud[1] - 100                          # first block of the 0.5 s speech
    assert (cmd['device_id'], cmd['action']) == (2, 'OFF')
    assert cmd['utterance_start_monotonic_ms'] == pytest.approx(speech_start, abs=1)  # blip ignored
    assert cmd['speech_start_monotonic_ms'] == pytest.approx(loud[0] - 100, abs=1)    # first activity
    assert 0 <= cmd['speech_end_monotonic_ms'] - loud[-1] <= 105                     # 1-block resolution
    assert 450 <= cmd['endpoint_delay_ms'] <= 800

    states = [(i, e) for i, e in enumerate(lines) if e.get('event_kind') == 'voice_state']
    before = [e for i, e in states if i < commands[0]]
    after = [e for i, e in states if i > commands[0]]
    assert before[-1]['speaking'] is True                 # still speaking when the FINAL is printed
    assert before[-1]['utterance_start_monotonic_ms'] == pytest.approx(speech_start, abs=1)
    assert after[0]['speaking'] is False                  # idle only AFTER the command line
    csv_header = next((tmp_path / 'results').glob('run_voice_*/voice_events.csv')).read_text().splitlines()[0]
    assert 'utterance_start_monotonic_ms' in csv_header
