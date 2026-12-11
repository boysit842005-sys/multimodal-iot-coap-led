"""Offline microphone -> six English commands. Local JSON/CSV only."""
import argparse
import csv
import json
import queue
import re
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_NAME = 'vosk-model-small-en-us-0.15'
MODEL_URL = 'https://alphacephei.com/vosk/models/' + MODEL_NAME + '.zip'
COMMANDS = {
    'light one on': (1, 'ON'), 'light one off': (1, 'OFF'),
    'light two on': (2, 'ON'), 'light two off': (2, 'OFF'),
    'light three on': (3, 'ON'), 'light three off': (3, 'OFF'),
}


def normalize(text):
    return re.sub(r'\s+', ' ', text.lower()).strip()


def parse_result(result, threshold):
    text = normalize(result.get('text', ''))
    words = result.get('result', [])
    confidence = sum(w.get('conf', 0) for w in words) / len(words) if words else 0.0
    if text not in COMMANDS:
        return text, confidence, None, 'unknown'
    if confidence < threshold:
        return text, confidence, None, 'low_confidence'
    return text, confidence, COMMANDS[text], 'accepted'


class VoiceActivity:
    """Whether an utterance is in progress, from the energy detector's blocks.

    Times are host monotonic ms; a block's callback time marks its END.
    speaking:        an active block within the last hangover_ms. It must cover
                     Vosk's endpointing silence until the FINAL is emitted
                     (measured median 0.7 s); if it ran out first, the arbiter
                     would stop waiting and the FINAL would miss its group.
    burst_start_ms:  start of the last contiguous speech burst; a pause of at
                     least burst_gap_ms starts a new burst, so noise heard long
                     before the command does not move the utterance start.
    first_ms / last_active_ms: first and last active block since the last FINAL.
    """
    def __init__(self, block_ms=100.0, burst_gap_ms=400.0, hangover_ms=2000.0):
        self.block_ms, self.burst_gap_ms, self.hangover_ms = block_ms, burst_gap_ms, hangover_ms
        self.reset()

    def reset(self):
        self.first_ms = self.burst_start_ms = self.last_active_ms = None

    def active_block(self, end_ms):
        start = end_ms - self.block_ms
        if self.last_active_ms is None or end_ms - self.last_active_ms - self.block_ms >= self.burst_gap_ms:
            self.burst_start_ms = start
        if self.first_ms is None:
            self.first_ms = start
        self.last_active_ms = end_ms

    def speaking(self, now_ms):
        return self.last_active_ms is not None and now_ms - self.last_active_ms < self.hangover_ms


def download_model(destination):
    import tempfile
    import urllib.request
    import zipfile
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        print('Model path already exists:', destination)
        return
    print('Downloading official English model (~40 MB)...', flush=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        temp = Path(temp)
        archive = temp / 'model.zip'
        urllib.request.urlretrieve(MODEL_URL, archive)
        with zipfile.ZipFile(archive) as z:
            unpack = temp / 'unpack'
            for item in z.infolist():
                target = (unpack / item.filename).resolve()
                if not target.is_relative_to(unpack.resolve()):
                    raise ValueError('Invalid model archive path.')
                if (item.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError('Unexpected symbolic link in archive.')
            z.extractall(unpack)
        model = unpack / MODEL_NAME
        if not (model / 'am/final.mdl').is_file():
            raise ValueError('Archive does not contain the expected model.')
        model.replace(destination)
    print('Model ready:', destination)


def self_test():
    for phrase, command in COMMANDS.items():
        data = {'text': '  ' + phrase.upper() + '  ', 'result': [{'conf': 0.9}] * 3}
        assert parse_result(data, 0.6)[2] == command
    assert parse_result({'text': 'hello'}, 0.6)[2] is None
    assert parse_result({'text': 'light one on', 'result': [{'conf': 0.3}]}, 0.6)[3] == 'low_confidence'
    assert parse_result({'text': '[unk] light one on'}, 0.6)[2] is None
    print('PASS: six commands, normalization, unknown and confidence rejection.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=ROOT / 'models' / MODEL_NAME)
    parser.add_argument('--download-model', action='store_true')
    parser.add_argument('--list-devices', action='store_true')
    parser.add_argument('--device', type=int)
    parser.add_argument('--samplerate', type=int, default=16000)
    parser.add_argument('--threshold', type=float, default=0.6)
    parser.add_argument('--activity-floor', type=float, default=0.003,
                        help='Normalized RMS activity floor; default preserves previous behavior.')
    parser.add_argument('--activity-noise-ratio', type=float, default=2.0,
                        help='Activity threshold relative to background RMS; must be > 1.')
    parser.add_argument('--no-denoise', action='store_true')
    parser.add_argument('--unrestricted', action='store_true', help='Decode full vocabulary instead of command grammar.')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.download_model:
        download_model(args.model.resolve())
        return
    import sounddevice as sd
    if args.list_devices:
        print(sd.query_devices())
        return
    from vosk import Model, KaldiRecognizer, SetLogLevel
    if not args.model.is_dir():
        raise RuntimeError('Missing model. Run: python voice.py --download-model')
    if not 0 <= args.threshold <= 1:
        raise ValueError('threshold must be between 0 and 1')
    sd.check_input_settings(device=args.device, channels=1, dtype='int16', samplerate=args.samplerate)
    SetLogLevel(-1)
    model = Model(str(args.model))
    if args.unrestricted:
        recognizer = KaldiRecognizer(model, args.samplerate)
    else:
        recognizer = KaldiRecognizer(model, args.samplerate, json.dumps([*COMMANDS, '[unk]']))
    recognizer.SetWords(True)
    audio = queue.Queue(maxsize=8)
    discontinuity = threading.Event()

    def callback(indata, frames, timing, status):
        # No decoding, disk access, printing or network in the audio callback.
        if status:
            discontinuity.set()
        try:
            audio.put_nowait((bytes(indata), time.monotonic_ns() / 1e6))
        except queue.Full:
            discontinuity.set()

    session = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:6]
    out = ROOT.parent / 'results' / ('run_voice_' + session)
    out.mkdir(parents=True, exist_ok=False)
    settings = {**vars(args), 'model': str(args.model.resolve()), 'commands': COMMANDS}
    (out / 'config.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    fields = ['command_id', 'source', 'text', 'device_id', 'action', 'confidence', 'decision',
              'audio_callback_monotonic_ms', 'recognized_monotonic_ms', 'decode_ms', 'utc',
              'audio_activity_blocks', 'activity_threshold', 'activity_noise_rms', 'sqi',
              'speech_start_monotonic_ms', 'utterance_start_monotonic_ms',
              'speech_end_monotonic_ms', 'endpoint_delay_ms']
    from audio_frontend import AudioFrontend
    frontend = AudioFrontend(args.samplerate, enabled=not args.no_denoise,
                             activity_floor=args.activity_floor, activity_noise_ratio=args.activity_noise_ratio)
    active_blocks = 0
    quality_values = []
    # Speech boundaries from the energy detector (see VoiceActivity). Vosk
    # finalizes after its endpointer has heard enough silence (endpoint_delay_ms).
    activity = VoiceActivity()
    count = 0
    state = dict(count=0, speaking=None, emitted_ms=-1e18)

    def emit_state(now_ms, force=False):
        """voice_state for main.py's arbiter: speaking/idle, re-sent periodically
        (300 ms while speaking, 500 ms while idle) so the arbiter knows it is live."""
        speaking = activity.speaking(now_ms)
        interval = 300 if speaking else 500
        if not force and speaking == state['speaking'] and now_ms - state['emitted_ms'] < interval:
            return
        state.update(count=state['count'] + 1, speaking=speaking, emitted_ms=now_ms)
        print(json.dumps(dict(event_kind='voice_state', source='voice',
                              command_id=f'voice-state-{session}-{state["count"]:06d}',
                              speaking=speaking, observed_monotonic_ms=round(now_ms, 3),
                              utterance_start_monotonic_ms=activity.burst_start_ms if speaking else None)),
              flush=True)
    print('Keep quiet for 1.5 seconds for background calibration.', flush=True)
    print('Activity settings: floor=%g; noise ratio=%g; minimum active blocks=2' %
          (args.activity_floor,args.activity_noise_ratio), flush=True)
    print('Speak one command, then pause until FINAL appears. Ctrl+C to stop.')
    print('Commands:', ', '.join(COMMANDS))
    print('Recognized commands go to main.py, which decides and sends; CSV:', out / 'voice_events.csv', flush=True)
    try:
        with (out / 'voice_events.csv').open('w', newline='', encoding='utf-8') as log:
            writer = csv.DictWriter(log, fieldnames=fields)
            writer.writeheader()
            log.flush()
            with sd.RawInputStream(device=args.device, samplerate=args.samplerate,
                                   blocksize=max(1, int(args.samplerate * 0.1)),
                                   channels=1, dtype='int16', callback=callback):
                while True:
                    emit_state(time.monotonic_ns() / 1e6)
                    if discontinuity.is_set():
                        discontinuity.clear()
                        recognizer.Reset()
                        active_blocks = 0
                        quality_values = []
                        activity.reset()
                        emit_state(time.monotonic_ns() / 1e6, force=True)
                        while True:
                            try:
                                audio.get_nowait()
                            except queue.Empty:
                                break
                        print('Audio interrupted/backlog: discarded segment. Please repeat.', flush=True)
                    try:
                        data, received = audio.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    if time.monotonic_ns() / 1e6 - received > 400:
                        discontinuity.set()
                        continue
                    data, metrics = frontend.process(data)
                    if metrics['calibrating']:
                        recognizer.Reset()
                        continue
                    if metrics['active']:
                        active_blocks += 1
                        quality_values.append(metrics['sqi'])
                        activity.active_block(received)
                        emit_state(time.monotonic_ns() / 1e6)
                    started = time.perf_counter()
                    finalized = recognizer.AcceptWaveform(data)
                    decode_ms = (time.perf_counter() - started) * 1000
                    if not finalized:
                        continue
                    result = json.loads(recognizer.Result())
                    recognized = time.monotonic_ns() / 1e6
                    text, confidence, command, decision = parse_result(result, args.threshold)
                    segment_quality = sum(quality_values)/len(quality_values) if quality_values else 0.0
                    segment_start, segment_end = activity.first_ms, activity.last_active_ms
                    utterance_start = activity.burst_start_ms
                    activity_count = active_blocks
                    active_blocks, quality_values = 0, []
                    activity.reset()
                    if not text:
                        emit_state(time.monotonic_ns() / 1e6, force=True)
                        continue
                    if activity_count < 2:
                        command, decision = None, 'insufficient_audio_activity'

                    # Final results only: partial updates never emit commands.
                    event = dict(command_id='', source='voice', text=text,
                                 device_id='', action='', confidence=round(confidence, 4), decision=decision,
                                 audio_callback_monotonic_ms=round(received, 3),
                                 recognized_monotonic_ms=round(recognized, 3),
                                 decode_ms=round(decode_ms, 3), utc=datetime.now(timezone.utc).isoformat(),
                                 audio_activity_blocks=activity_count,
                                 activity_threshold=round(metrics['activity_threshold'],6),
                                 activity_noise_rms=round(metrics['noise_rms'],6),
                                 sqi=round(segment_quality, 4),
                                 speech_start_monotonic_ms=segment_start,
                                 utterance_start_monotonic_ms=utterance_start,
                                 speech_end_monotonic_ms=segment_end,
                                 endpoint_delay_ms=(round(recognized - segment_end, 3)
                                                    if segment_end is not None else None))
                    if command is not None:
                        count += 1
                        event.update(command_id=f'voice-{session}-{count:04d}', device_id=command[0], action=command[1])
                        # start/end_monotonic_ms kept for older log readers.
                        emitted = dict(event, start_monotonic_ms=segment_start,
                                       end_monotonic_ms=segment_end)
                        print(json.dumps(emitted), flush=True)
                    else:
                        print(f'FINAL rejected ({decision}): {text} | score={confidence:.2f} '
                              f'| active_blocks={activity_count}/2 '
                              f'| current_activity_threshold={metrics["activity_threshold"]:.6f} '
                              f'| current_noise_rms={metrics["noise_rms"]:.6f}', flush=True)
                    # Idle only AFTER the command line: the arbiter must see the
                    # command before it stops waiting for this utterance.
                    emit_state(time.monotonic_ns() / 1e6, force=True)
                    writer.writerow(event)
                    log.flush()
    except KeyboardInterrupt:
        print('\nStopped. CSV saved.')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
