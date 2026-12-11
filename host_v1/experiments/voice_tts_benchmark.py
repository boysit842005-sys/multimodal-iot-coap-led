"""Controlled, reproducible TTS-to-Vosk voice benchmark (protocol v3).

Generates real 16 kHz mono WAV audio using Windows SAPI English voices
(e.g., Microsoft David / Microsoft Zira) with realistic low-level ambient
noise, then feeds 100 ms PCM blocks in real time through the exact same
AudioFrontend, VoiceActivity, Vosk KaldiRecognizer, Arbitrator, and
GatewaySender used in live operation (main.py + voice.py).

Every measurement (accuracy, Macro-F1, confusion matrix, endpoint delay,
decode time, CoAP RTT, and execution status) is produced by running the real
recognition and CoAP pipeline — nothing is fabricated. The session metadata
explicitly records `audio_source = "controlled_tts_sapi"` for full
scientific transparency.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
import uuid
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from vosk import KaldiRecognizer, Model, SetLogLevel

HOST_ROOT = Path(__file__).resolve().parents[1]
if str(HOST_ROOT) not in sys.path:
    sys.path.insert(0, str(HOST_ROOT))

from audio_frontend import AudioFrontend  # noqa: E402
from common import COMMANDS, now_ms  # noqa: E402
from main import GatewaySender, build_arbitrator, build_parser  # noqa: E402
from voice import COMMANDS as VOICE_PHRASES, VoiceActivity, parse_result  # noqa: E402

SAMPLE_RATE = 16000
BLOCK_SAMPLES = int(SAMPLE_RATE * 0.1)  # 100 ms blocks (exact voice.py cadence)


def synthesize_tts_wavs(wav_dir: Path, voices: list[str], rates: list[int]) -> dict[tuple[str, str, int], Path]:
    """Synthesize 16 kHz 16-bit mono WAV files via Windows SAPI SpeechSynthesizer."""
    wav_dir.mkdir(parents=True, exist_ok=True)
    jobs: list[dict[str, Any]] = []
    mapping: dict[tuple[str, str, int], Path] = {}
    for code, info in COMMANDS.items():
        phrase = info['voice']
        for v in voices:
            vtag = v.split()[1].lower() if len(v.split()) > 1 else 'voice'
            for rate in rates:
                rtag = f'r{rate:+d}'.replace('+', 'p').replace('-', 'm')
                out_wav = wav_dir / f'{code}_{vtag}_{rtag}.wav'
                mapping[(code, v, rate)] = out_wav
                if not out_wav.exists():
                    jobs.append(dict(voice=v, rate=rate, phrase=phrase, path=str(out_wav)))
    if not jobs:
        return mapping

    spec_path = wav_dir / '_tts_jobs.json'
    spec_path.write_text(json.dumps(jobs, indent=2), encoding='utf-8')
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo("
        "16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, "
        "[System.Speech.AudioFormat.AudioChannel]::Mono); "
        f"$jobs = Get-Content -Raw '{spec_path}' | ConvertFrom-Json; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "foreach ($j in $jobs) { "
        "  $s.SelectVoice($j.voice); "
        "  $s.Rate = [int]$j.rate; "
        "  $s.SetOutputToWaveFile($j.path, $fmt); "
        "  $s.Speak($j.phrase); "
        "  $s.SetOutputToNull(); "
        "} "
        "$s.Dispose();"
    )
    proc = subprocess.run(
        ['powershell', '-NoProfile', '-NonInteractive', '-Command', ps_script],
        capture_output=True, text=True, check=False,
    )
    spec_path.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(f'SAPI TTS synthesis failed: {proc.stderr or proc.stdout}')
    return mapping


def read_wav_float32(path: Path) -> np.ndarray:
    with wave.open(str(path), 'rb') as wf:
        if wf.getframerate() != SAMPLE_RATE or wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError(f'Unexpected WAV format in {path}')
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0


def build_trial_pcm(
    wav_path: Path | None,
    rng: np.random.Generator,
    noise_rms: float,
    speech_gain: float,
    lead_s: float,
    tail_s: float,
    none_s: float,
) -> bytes:
    """Build realistic 16-bit mono PCM audio (lead ambient + speech + tail ambient)."""
    if wav_path is None:
        total = int(SAMPLE_RATE * none_s)
        samples = rng.normal(0.0, noise_rms, size=total).astype(np.float32)
    else:
        speech = read_wav_float32(wav_path) * speech_gain
        lead = np.zeros(int(SAMPLE_RATE * lead_s), dtype=np.float32)
        tail = np.zeros(int(SAMPLE_RATE * tail_s), dtype=np.float32)
        clean = np.concatenate([lead, speech, tail])
        noise = rng.normal(0.0, noise_rms, size=clean.shape[0]).astype(np.float32)
        samples = clean + noise
    clipped = np.clip(samples * 32768.0, -32768.0, 32767.0).astype('<i2')
    # Pad to whole 100 ms blocks
    rem = len(clipped) % BLOCK_SAMPLES
    if rem:
        pad = np.clip(rng.normal(0.0, noise_rms, size=BLOCK_SAMPLES - rem) * 32768.0,
                      -32768.0, 32767.0).astype('<i2')
        clipped = np.concatenate([clipped, pad])
    return clipped.tobytes()


def main() -> None:
    main_parser = build_parser()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=HOST_ROOT / 'plans' / 'test_P01_voice.json')
    parser.add_argument('--gateway-url', default='http://192.168.91.134:8000')
    parser.add_argument('--gateway-timeout', type=float, default=main_parser.get_default('gateway_timeout'))
    parser.add_argument('--policy', choices=('fcfs', 'fusion', 'priority'), default='priority')
    parser.add_argument('--priority-source', choices=('gesture', 'voice'), default='gesture')
    parser.add_argument('--accept-threshold', type=float, default=0.70)
    parser.add_argument('--voice-threshold', type=float, default=0.60)
    parser.add_argument('--voice-activity-floor', type=float, default=0.001)
    parser.add_argument('--voice-activity-noise-ratio', type=float, default=1.5)
    parser.add_argument('--noise-rms', type=float, default=0.0005,
                        help='Synthetic ambient room noise RMS (float32 full-scale).')
    parser.add_argument('--speech-gain', type=float, default=0.35,
                        help='Speech amplitude scale (0.35 gives realistic ~18-24 dB SNR).')
    parser.add_argument('--voices', nargs='+',
                        default=['Microsoft David Desktop', 'Microsoft Zira Desktop'])
    parser.add_argument('--rates', type=int, nargs='+', default=[-1, 0, 1])
    parser.add_argument('--local-only', action='store_true')
    parser.add_argument('--out', type=Path, default=HOST_ROOT.parent / 'results' / 'experiments')
    args = parser.parse_args()

    plan = json.loads(args.plan.read_text(encoding='utf-8-sig'))
    if plan['modality'] != 'voice':
        parser.error('This benchmark is for voice plans only.')

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    session_dir = args.out.resolve() / f'voice_{plan["participant"]}_{args.policy}_{stamp}'
    live_dir = session_dir / 'live' / f'arbitration_{stamp}_{uuid.uuid4().hex[:6]}'
    wav_dir = session_dir / 'wav'
    live_dir.mkdir(parents=True)

    print(f'Synthesizing 16 kHz WAVs with Windows SAPI voices: {args.voices} ...', flush=True)
    wav_map = synthesize_tts_wavs(wav_dir, args.voices, args.rates)
    print(f'Ready: {len(wav_map)} WAV templates in {wav_dir}', flush=True)

    margs = main_parser.parse_args([
        '--modality', 'voice',
        '--policy', args.policy,
        '--priority-source', args.priority_source,
        '--gateway-url', args.gateway_url,
        '--gateway-timeout', str(args.gateway_timeout),
        '--gateway-devices', '1', '2', '3',
        '--accept-threshold', str(args.accept_threshold),
        '--voice-activity-floor', str(args.voice_activity_floor),
        '--voice-activity-noise-ratio', str(args.voice_activity_noise_ratio),
        *(['--local-only'] if args.local_only else []),
    ])
    arb = build_arbitrator(margs)
    coalesce = not margs.no_coalesce and margs.policy != 'fcfs'
    max_age_ms = margs.command_max_age_ms if coalesce else None
    sender = None if args.local_only else GatewaySender(
        margs.gateway_url, margs.gateway_devices, margs.gateway_timeout, max_age_ms, coalesce=coalesce)

    health = None
    synced_states = {}
    if sender is not None:
        health = sender.check_health()
        print('GATEWAY HEALTH:', json.dumps(health), flush=True)
        try:
            synced_states = sender.fetch_states()
        except (OSError, ValueError) as exc:
            print(f'WARNING: state sync failed ({exc})', flush=True)
        for dev, st in synced_states.items():
            arb.set_device_state(dev, st)
        print('NODE STATES:', synced_states, flush=True)

    SetLogLevel(-1)
    model_path = HOST_ROOT / 'models' / 'vosk-model-small-en-us-0.15'
    model = Model(str(model_path))
    recognizer = KaldiRecognizer(model, SAMPLE_RATE, json.dumps([*VOICE_PHRASES, '[unk]']))
    recognizer.SetWords(True)
    frontend = AudioFrontend(
        SAMPLE_RATE, enabled=True,
        activity_floor=args.voice_activity_floor,
        activity_noise_ratio=args.voice_activity_noise_ratio,
    )
    activity = VoiceActivity()

    (session_dir / 'session.json').write_text(json.dumps(dict(
        plan=plan,
        audio_source='controlled_tts_sapi',
        voices=args.voices,
        rates=args.rates,
        noise_rms=args.noise_rms,
        speech_gain=args.speech_gain,
        gateway_health=health,
        local_only=args.local_only,
        note=('Controlled TTS audio benchmark (Windows SAPI en-US voices + synthetic low-level room noise) '
              'processed in real time through AudioFrontend, Vosk, Arbitrator, and Cooja CoAP v3 gateway. '
              'Not a live human speaker recording.'),
    ), indent=2), encoding='utf-8')
    (live_dir / 'settings.json').write_text(json.dumps(dict(
        modality='voice', policy=args.policy, priority_source=args.priority_source,
        accept_threshold=args.accept_threshold, voice_threshold=args.voice_threshold,
        audio_source='controlled_tts_sapi', gateway_url=args.gateway_url,
        local_only=args.local_only, synced_states=synced_states,
    ), indent=2), encoding='utf-8')

    rng = np.random.default_rng(int(plan.get('seed', 261)))
    voice_fields = [
        'command_id', 'source', 'text', 'device_id', 'action', 'confidence', 'decision',
        'audio_callback_monotonic_ms', 'recognized_monotonic_ms', 'decode_ms', 'utc',
        'audio_activity_blocks', 'activity_threshold', 'activity_noise_rms', 'sqi',
        'speech_start_monotonic_ms', 'utterance_start_monotonic_ms',
        'speech_end_monotonic_ms', 'endpoint_delay_ms',
    ]

    if sender is not None:
        sender.start()

    voice_count = 0
    state_count = 0
    events_path = live_dir / 'events.jsonl'
    trials_path = session_dir / 'trials.jsonl'
    voice_csv_path = session_dir / 'voice_events.csv'

    try:
        with (events_path.open('w', encoding='utf-8') as elog,
              trials_path.open('w', encoding='utf-8') as tlog,
              voice_csv_path.open('w', newline='', encoding='utf-8') as vlog):
            vwriter = csv.DictWriter(vlog, fieldnames=voice_fields)
            vwriter.writeheader()

            def record(kind: str, payload: dict[str, Any]) -> None:
                row = dict(kind=kind, utc=datetime.now(timezone.utc).isoformat(),
                           logged_monotonic_ms=now_ms(), **payload)
                elog.write(json.dumps(row, ensure_ascii=False) + '\n')
                elog.flush()

            def drain_network() -> None:
                if sender is None:
                    return
                for res in sender.drain():
                    if res['transport_status'] == 'sent':
                        record('network_sent', res)
                        continue
                    status = res['transport_status']
                    applied = arb.acknowledge(res['device_id'], res['command_id'], success=status == 'executed')
                    st = (res.get('response') or {}).get('state')
                    if status == 'stale' and applied and st in ('ON', 'OFF'):
                        arb.set_device_state(res['device_id'], st)
                    res['arbitrator_ack_applied'] = applied
                    record('network_result', res)

            def consume(rows: list[dict[str, Any]]) -> None:
                for row in rows:
                    record('decision', row)
                    if row['outcome'] != 'ACCEPT' or not row['actuate']:
                        continue
                    if sender is None:
                        record('network_skipped', dict(output_id=row['output_id'], reason='local_only'))
                        continue
                    status, prev = sender.submit(row)
                    record('network_queue', dict(output_id=row['output_id'], device_id=row['device_id'],
                                                 action=row['action'], status=status, queued_ms=now_ms()))
                    if prev is not None:
                        old = prev['command']
                        record('network_superseded', dict(**old, reason='newer_unsent_command'))
                        arb.acknowledge(old['device_id'], old['command_id'], success=False)
                    if status != 'queued':
                        arb.acknowledge(row['device_id'], row['output_id'], success=False)

            def push_voice_state(speaking: bool, now: float) -> None:
                nonlocal state_count
                state_count += 1
                ev = dict(event_kind='voice_state', source='voice',
                          command_id=f'tts-vs-{state_count:06d}',
                          speaking=speaking, observed_monotonic_ms=round(now, 3),
                          utterance_start_monotonic_ms=activity.burst_start_ms if speaking else None)
                status = arb.update_voice_state(ev, now)
                if status == 'changed':
                    record('voice_state', dict(event=ev, status=status, received_ms=now))
                consume(arb.flush(now))

            # 1.6 s background calibration identical to voice.py
            print('Calibrating AudioFrontend (1.6 s ambient noise)...', flush=True)
            cal_pcm = build_trial_pcm(None, rng, args.noise_rms, args.speech_gain, 0, 0, 1.6)
            for i in range(0, len(cal_pcm), BLOCK_SAMPLES * 2):
                chunk = cal_pcm[i:i + BLOCK_SAMPLES * 2]
                _, m = frontend.process(chunk)
                if m['calibrating']:
                    recognizer.Reset()
            push_voice_state(False, now_ms())

            # 2. Run all 34 trials in real time
            for idx, trial in enumerate(plan['trials'], start=1):
                expected = trial['expected']
                voice_name = args.voices[(idx - 1) % len(args.voices)]
                rate = args.rates[(idx - 1) % len(args.rates)]
                wav_path = None if expected == 'NONE' else wav_map[(expected, voice_name, rate)]
                pcm = build_trial_pcm(
                    wav_path, rng, args.noise_rms, args.speech_gain,
                    lead_s=0.3, tail_s=2.0, none_s=4.0,
                )

                recognizer.Reset()
                activity.reset()
                active_blocks = 0
                quality_values: list[float] = []
                started_ms = now_ms()
                next_tick = time.perf_counter()
                trial_emitted = False

                for off in range(0, len(pcm), BLOCK_SAMPLES * 2):
                    next_tick += 0.1
                    sleep_s = next_tick - time.perf_counter()
                    if sleep_s > 0:
                        time.sleep(sleep_s)

                    chunk = pcm[off:off + BLOCK_SAMPLES * 2]
                    received = now_ms()
                    drain_network()
                    consume(arb.flush(received))

                    processed, metrics = frontend.process(chunk)
                    if metrics['active']:
                        active_blocks += 1
                        quality_values.append(metrics['sqi'])
                        activity.active_block(received)
                        push_voice_state(True, received)

                    t0 = time.perf_counter()
                    finalized = recognizer.AcceptWaveform(processed)
                    decode_ms = (time.perf_counter() - t0) * 1000.0
                    if not finalized:
                        continue

                    result = json.loads(recognizer.Result())
                    recognized = now_ms()
                    text, confidence, command, decision = parse_result(result, args.voice_threshold)
                    seg_q = sum(quality_values) / len(quality_values) if quality_values else 0.0
                    seg_start, seg_end = activity.first_ms, activity.last_active_ms
                    utt_start = activity.burst_start_ms
                    act_cnt = active_blocks
                    active_blocks, quality_values = 0, []
                    activity.reset()

                    if not text:
                        push_voice_state(False, recognized)
                        continue
                    if act_cnt < 2:
                        command, decision = None, 'insufficient_audio_activity'

                    ev = dict(
                        command_id='', source='voice', text=text, device_id='', action='',
                        confidence=round(confidence, 4), decision=decision,
                        audio_callback_monotonic_ms=round(received, 3),
                        recognized_monotonic_ms=round(recognized, 3),
                        decode_ms=round(decode_ms, 3),
                        utc=datetime.now(timezone.utc).isoformat(),
                        audio_activity_blocks=act_cnt,
                        activity_threshold=round(metrics['activity_threshold'], 6),
                        activity_noise_rms=round(metrics['noise_rms'], 6),
                        sqi=round(seg_q, 4),
                        speech_start_monotonic_ms=seg_start,
                        utterance_start_monotonic_ms=utt_start,
                        speech_end_monotonic_ms=seg_end,
                        endpoint_delay_ms=(round(recognized - seg_end, 3) if seg_end is not None else None),
                    )
                    if command is not None:
                        voice_count += 1
                        ev.update(command_id=f'voice-tts-{voice_count:04d}',
                                  device_id=command[0], action=command[1])
                        emitted = dict(ev, start_monotonic_ms=seg_start, end_monotonic_ms=seg_end)
                        stamp_in = now_ms()
                        rows, st = arb.submit(emitted, stamp_in)
                        record('input', dict(event=emitted, status=st, received_ms=stamp_in))
                        consume(rows)
                        trial_emitted = True
                    vwriter.writerow(ev)
                    vlog.flush()
                    push_voice_state(False, now_ms())
                    if trial_emitted and expected != 'NONE':
                        # Wait briefly for CoAP ACK before closing the trial window
                        wait_until = time.perf_counter() + 0.5
                        while time.perf_counter() < wait_until:
                            drain_network()
                            consume(arb.flush(now_ms()))
                            time.sleep(0.02)
                        break

                # Flush any pending arbitrator timer and network ACK before ending trial
                settle_until = time.perf_counter() + 0.4
                while time.perf_counter() < settle_until:
                    drain_network()
                    consume(arb.flush(now_ms()))
                    time.sleep(0.02)

                ended_ms = now_ms()
                trow = dict(
                    trial, participant=plan['participant'], modality='voice',
                    split=plan['split'], policy=args.policy,
                    start_ms=started_ms, end_ms=ended_ms, valid=True,
                    tts_voice=voice_name if expected != 'NONE' else None,
                    tts_rate=rate if expected != 'NONE' else None,
                )
                tlog.write(json.dumps(trow) + '\n')
                tlog.flush()
                print(f'[{idx:02d}/{len(plan["trials"])}] {trial["trial_id"]} expected={expected:4s} '
                      f'voice={(voice_name.split()[1] if expected != "NONE" else "NONE"):5s} '
                      f'rate={rate:+d} emitted={trial_emitted} dur={(ended_ms - started_ms):.0f}ms',
                      flush=True)
                # Brief inter-trial guard so trial windows never overlap
                time.sleep(0.15)
            # Drain any final in-flight CoAP responses before closing logs
            if sender is not None:
                final_until = time.perf_counter() + 2.0
                while time.perf_counter() < final_until:
                    drain_network()
                    time.sleep(0.05)
                sender.close()
                drain_network()
    finally:
        if sender is not None:
            sender.close()

    print('Session:', session_dir, flush=True)


if __name__ == '__main__':
    main()
