"""Prompt labeled human trials while main.py runs (protocol v3).

Timestamps mark the GO/STOP cue on Windows, not physical speech/gesture onset.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from common import COMMANDS, now_ms
from main import build_parser

# Same defaults as main.py, so labeled trials measure the configuration that runs live.
MAIN = build_parser()

HOST_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--gateway-url', default=MAIN.get_default('gateway_url'))
    parser.add_argument('--gateway-timeout', type=float, default=MAIN.get_default('gateway_timeout'))
    parser.add_argument('--device', type=int, default=None, help='Microphone index for voice.py')
    parser.add_argument('--camera', type=int, default=MAIN.get_default('camera'))
    parser.add_argument('--seconds', type=float, default=7.0)
    parser.add_argument('--policy', choices=('fcfs', 'fusion', 'priority'), default=MAIN.get_default('policy'))
    parser.add_argument('--priority-source', choices=('gesture', 'voice'), default=MAIN.get_default('priority_source'))
    parser.add_argument('--accept-threshold', type=float, default=MAIN.get_default('accept_threshold'))
    parser.add_argument('--voice-activity-floor', type=float, default=MAIN.get_default('voice_activity_floor'))
    parser.add_argument('--voice-activity-noise-ratio', type=float,
                        default=MAIN.get_default('voice_activity_noise_ratio'))
    parser.add_argument('--no-denoise', action='store_true')
    parser.add_argument('--no-state-sync', action='store_true')
    parser.add_argument('--local-only', action='store_true')
    parser.add_argument('--out', type=Path, default=HOST_ROOT.parent / 'results' / 'experiments')
    args = parser.parse_args()

    if not 0 < args.voice_activity_floor <= 1 or not 1 < args.voice_activity_noise_ratio < float('inf'):
        parser.error('Invalid voice activity settings')
    if not 3 <= args.seconds <= 60:
        parser.error('--seconds must be 3..60')
    if not 12 <= args.gateway_timeout <= 100:
        parser.error('--gateway-timeout must be 12..100')

    plan = json.loads(args.plan.read_text(encoding='utf-8-sig'))
    if plan['modality'] not in ('voice', 'gesture'):
        parser.error('Separate voice and gesture plans only')
    if any(t['expected'] not in (*COMMANDS, 'NONE') for t in plan['trials']):
        parser.error('Invalid trial labels in plan')

    session = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out = args.out.resolve() / f'{plan["modality"]}_{plan["participant"]}_{args.policy}_{session}'
    out.mkdir(parents=True)

    cmd = [
        sys.executable, '-u', str(HOST_ROOT / 'main.py'),
        '--modality', plan['modality'],
        '--policy', args.policy,
        '--priority-source', args.priority_source,
        '--camera', str(args.camera),
        '--gateway-url', args.gateway_url,
        '--gateway-timeout', str(args.gateway_timeout),
        '--gateway-devices', '1', '2', '3',
        '--accept-threshold', str(args.accept_threshold),
        '--voice-activity-floor', str(args.voice_activity_floor),
        '--voice-activity-noise-ratio', str(args.voice_activity_noise_ratio),
        '--results-dir', str(out / 'live'),
    ]
    if args.device is not None:
        cmd.extend(['--device', str(args.device)])
    if args.local_only:
        cmd.append('--local-only')
    if args.no_denoise:
        cmd.append('--no-denoise')
    if args.no_state_sync:
        cmd.append('--no-state-sync')

    meta = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (out / 'session.json').write_text(json.dumps(dict(
        plan=plan, arguments=meta, command=cmd,
        timing='Cue time on host; includes human reaction. Not physical speech/gesture onset.',
    ), indent=2), encoding='utf-8')

    stopfile = HOST_ROOT / 'stop.request'
    stopfile.unlink(missing_ok=True)
    with (out / 'console.log').open('w', encoding='utf-8') as console:
        proc = subprocess.Popen(cmd, cwd=HOST_ROOT, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True,
                                encoding='utf-8', errors='replace', bufsize=1)

        def reader() -> None:
            for line in proc.stdout:
                console.write(line)
                console.flush()
                print(line, end='', flush=True)

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        try:
            print('Wait for recognizer startup (keep quiet 1.5 s for audio calibration).')
            input('When ready, press Enter. ')
            with (out / 'trials.jsonl').open('a', encoding='utf-8') as f:
                for trial in plan['trials']:
                    if proc.poll() is not None:
                        raise RuntimeError('main.py stopped early; inspect console.log')
                    expected = trial['expected']
                    desc = ('NO COMMAND: remain quiet / lower hands' if expected == 'NONE'
                            else COMMANDS[expected][plan['modality']])
                    print(f'\nTrial {trial["trial_id"]}: {desc}')
                    input('Lower hand / stop speaking, then Enter to start. Act only after GO. ')
                    started = now_ms()
                    print('GO:', desc, flush=True)
                    until = time.monotonic() + args.seconds
                    while time.monotonic() < until:
                        if proc.poll() is not None:
                            raise RuntimeError('Recognizer stopped during trial')
                        time.sleep(0.05)
                    ended = now_ms()
                    print('STOP. Lower hand and stay quiet.', flush=True)
                    answer = input('Enter = valid trial; x = invalid execution: ').strip().lower()
                    row = dict(trial, participant=plan['participant'], modality=plan['modality'],
                               split=plan['split'], policy=args.policy,
                               start_ms=started, end_ms=ended, valid=answer != 'x')
                    f.write(json.dumps(row) + '\n')
                    f.flush()
                    # Guard against late decisions leaking into the next cue window.
                    guard_until = time.monotonic() + 1.5
                    while time.monotonic() < guard_until:
                        time.sleep(0.05)
        except KeyboardInterrupt:
            print('\nTrial session interrupted.')
        finally:
            stopfile.write_text('stop', encoding='utf-8')
            try:
                proc.wait(timeout=25)
            except subprocess.TimeoutExpired:
                if sys.platform == 'win32':
                    subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'],
                                   capture_output=True)
                else:
                    proc.terminate()
                proc.wait(timeout=5)
            thread.join(timeout=3)
            print('Session:', out)
            print(f'Analyze: python experiments/analyze.py --session "{out}"')


if __name__ == '__main__':
    main()
