"""Voice/gesture arbitration with an asynchronous HTTP-to-CoAP gateway sender."""
from __future__ import annotations

import argparse
import json
import queue
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from arbitration import Arbitrator
from command_seq import PROTOCOL_VERSION, SequenceAllocator

ROOT = Path(__file__).resolve().parent


def now_ms() -> float:
    return time.monotonic_ns() / 1e6


class GatewaySender:
    """One HTTP worker per device.

    Devices are independent: a slow or lost reply from one node never delays
    commands to the others. An 'unknown' outcome (no reply before the deadline)
    does not block the device: the arbiter marks its state unknown, so the next
    command is always sent (never a no-op), and the node's seq check guarantees
    that a late copy of the unknown command cannot override that newer command.

    coalesce=True: at most one command waits per device; a newer decision
    replaces an unsent older one (reported as superseded). coalesce=False: every
    decision is sent, in order (used for the fcfs baseline, so its command
    count and on/off flapping are measured as they are).
    max_age_ms: a waiting command older than this (since its decision) is
    dropped as expired_before_send; None never drops (used with coalesce=False,
    otherwise a slow first command would silently discard the ones behind it).
    """

    def __init__(self, url, devices, timeout=15.0, max_age_ms=1500.0, seq_allocator=None,
                 coalesce=True):
        from urllib.parse import urlsplit
        parsed = urlsplit(url)
        if (parsed.scheme != 'http' or not parsed.hostname or parsed.path not in ('', '/')
                or parsed.query or parsed.fragment or parsed.username or parsed.password):
            raise ValueError('gateway URL must be http://HOST:PORT with no path or credentials')
        self.url = url.rstrip('/')
        self.devices = frozenset(devices)
        self.timeout = timeout
        self.max_age_ms = max_age_ms
        self.coalesce = coalesce
        # seq is assigned at submit time, i.e. in arbitration decision order.
        self._seq = seq_allocator or SequenceAllocator()
        self._condition = threading.Condition()
        self._pending = {d: deque() for d in self.devices}
        self._results = queue.Queue(maxsize=64)
        self._stop = False
        self._threads = {d: threading.Thread(target=self._run, args=(d,), daemon=True)
                         for d in sorted(self.devices)}

    def check_health(self):
        from urllib.request import build_opener, ProxyHandler
        opener = build_opener(ProxyHandler({}))
        with opener.open(self.url + '/health', timeout=3) as response:
            body = response.read(16385)
            if len(body) > 16384:
                raise ValueError('Oversized health response')
            result = json.loads(body.decode('utf-8'))
        if not isinstance(result, dict) or result.get('mode') != 'coap':
            raise ValueError('Gateway must run the CoAP-enabled gateway.py')
        if result.get('protocol') != PROTOCOL_VERSION:
            raise ValueError(f'Gateway speaks /actuator protocol {result.get("protocol", 2)}, need '
                             f'{PROTOCOL_VERSION} (seq,id,ACTION); update gateway.py on the VM and the node firmware')
        nodes = result.get('devices', {})
        if not isinstance(nodes, dict) or any(str(d) not in nodes for d in self.devices):
            raise ValueError('Enabled devices are missing from gateway /health configuration')
        coap_timeout = result.get('coap_timeout_s')
        if isinstance(coap_timeout, (int, float)) and self.timeout < coap_timeout + 2:
            raise ValueError(f'--gateway-timeout ({self.timeout:g} s) must exceed the gateway CoAP '
                             f'deadline ({coap_timeout:g} s) by at least 2 s')
        return result

    def fetch_states(self, timeout=15.0):
        """Real LED state of each enabled device (GET /nodes/status, CoAP GET on
        the gateway); devices that did not answer are omitted."""
        from urllib.request import build_opener, ProxyHandler
        with build_opener(ProxyHandler({})).open(self.url + '/nodes/status', timeout=timeout) as response:
            body = response.read(16385)
        if len(body) > 16384:
            raise ValueError('Oversized status response')
        nodes = json.loads(body.decode('utf-8')).get('nodes', {})
        states = {}
        for device in self.devices:
            node = nodes.get(str(device)) or {}
            if node.get('online') is True and node.get('state') in ('ON', 'OFF'):
                states[device] = node['state']
        return states

    def start(self):
        for thread in self._threads.values():
            thread.start()

    def submit(self, row):
        device = row['device_id']
        with self._condition:
            if self._stop:
                return 'stopped', None
            if device not in self.devices:
                return 'device_disabled', None
            command = dict(command_id=row['output_id'], device_id=device, action=row['action'],
                           seq=self._seq.next(device))
            item = dict(command=command, queued_ms=now_ms(), decided_ms=row['decided_ms'])
            waiting = self._pending[device]
            previous = waiting.pop() if self.coalesce and waiting else None
            waiting.append(item)
            self._condition.notify_all()
            return 'queued', previous

    def _publish(self, item, status, **extra):
        result = dict(item['command'], transport_status=status,
                      decided_ms=item['decided_ms'], queued_ms=item['queued_ms'],
                      completed_ms=now_ms(), **extra)
        try:
            self._results.put_nowait(result)
        except queue.Full:
            # Do not continue sending when the owner cannot consume outcomes.
            with self._condition:
                self._stop = True
                for waiting in self._pending.values():
                    waiting.clear()

    def drain(self):
        while True:
            try:
                yield self._results.get_nowait()
            except queue.Empty:
                return

    def _request(self, command):
        from urllib.error import HTTPError
        from urllib.request import Request, build_opener, ProxyHandler
        request = Request(self.url + '/command', data=json.dumps(command).encode('utf-8'),
                          headers={'Content-Type': 'application/json'}, method='POST')
        opener = build_opener(ProxyHandler({}))
        try:
            response = opener.open(request, timeout=self.timeout)
        except HTTPError as exc:
            response = exc
        with response:
            code = response.code
            body = response.read(16385)
        if len(body) > 16384:
            raise ValueError('Oversized gateway response')
        payload = json.loads(body.decode('utf-8'))
        if not isinstance(payload, dict):
            raise ValueError('Invalid gateway response')
        matched = all(type(payload.get(k)) is type(v) and payload.get(k) == v
                      for k, v in command.items())
        success = (code == 200 and matched and payload.get('status') == 'executed'
                   and payload.get('executed') is True and payload.get('coap_code') == '2.04'
                   and payload.get('state') == command['action']
                   and payload.get('node_command_id') == command['command_id']
                   and payload.get('command_id_verified') is True)
        if success:
            return 'executed', code, payload
        # Definite non-execution reported by the node itself:
        # 4.12 = a newer seq was already applied; other 4.xx = request refused.
        if matched and code == 412 and payload.get('status') == 'stale':
            return 'stale', code, payload
        if matched and payload.get('status') == 'rejected' and payload.get('executed') is False:
            return 'node_rejected', code, payload
        # A local validation rejection made before CoAP is a definite non-send.
        if code in (400, 404, 409, 422):
            return 'gateway_rejected', code, payload
        return 'unknown', code, payload

    def _run(self, device):
        while True:
            with self._condition:
                while not self._pending[device] and not self._stop:
                    self._condition.wait()
                if self._stop:
                    return
                item = self._pending[device].popleft()
                if self.max_age_ms is not None and now_ms() - item['decided_ms'] > self.max_age_ms:
                    self._publish(item, 'expired_before_send')
                    continue
            sent_ms = now_ms()
            self._publish(item, 'sent', sent_ms=sent_ms)
            try:
                status, code, payload = self._request(item['command'])
                self._publish(item, status, sent_ms=sent_ms, http_code=code, response=payload)
            except Exception as exc:
                self._publish(item, 'unknown', sent_ms=sent_ms, error=str(exc))

    def close(self):
        with self._condition:
            self._stop = True
            cancelled = [item for waiting in self._pending.values() for item in waiting]
            for waiting in self._pending.values():
                waiting.clear()
            self._condition.notify_all()
        # An already transmitted request cannot be recalled. Allow its outcome to finish.
        deadline = time.monotonic() + self.timeout + 1
        for thread in self._threads.values():
            if thread.is_alive():
                thread.join(timeout=max(0, deadline - time.monotonic()))
        return cancelled, any(t.is_alive() for t in self._threads.values())


def build_arbitrator(args: argparse.Namespace) -> Arbitrator:
    return Arbitrator(
        window_ms=args.window_ms,
        conflict_margin_logodds=args.conflict_margin_logodds,
        latency_ms={'voice': args.voice_latency_ms, 'gesture': args.gesture_latency_ms},
        lateness_ms={'voice': args.voice_lateness_ms, 'gesture': args.gesture_lateness_ms},
        accept_threshold=args.accept_threshold,
        reject_threshold=args.reject_threshold,
        refractory_ms=args.refractory_ms,
        held_ttl_ms=args.held_ttl_ms,
        id_generator=lambda: uuid.uuid4().hex,
        policy=args.policy,
        priority_source=args.priority_source,
        priority_fallback=args.priority_fallback,
        sources=enabled_sources(args),
        max_confidence=args.max_confidence,
    )


def enabled_sources(args: argparse.Namespace) -> tuple[str, ...]:
    return ('voice', 'gesture') if args.modality == 'both' else (args.modality,)


def describe_policy(args: argparse.Namespace) -> str:
    if args.policy == 'fcfs':
        return 'fcfs (baseline): every recognized command is executed at once, no arbitration'
    if args.policy == 'fusion':
        return 'fusion: SQI-discounted log-odds; a close voice/gesture conflict is AMBIGUOUS'
    return (f'priority: log-odds fusion; on a voice/gesture conflict, {args.priority_source} '
            f'wins if its own confidence passes the thresholds')


def display_decision(row: dict[str, Any]) -> None:
    action = row['action'] or '-'
    print(
        f"DECISION {row['outcome']} | node={row['device_id']} action={action} "
        f"confidence={row['confidence']:.3f} | {row['reason']} "
        f"| wait={row['arbitration_wait_ms']:.1f}ms held={row.get('held_gesture_used', False)}",
        flush=True,
    )
    if row['outcome'] == 'ACCEPT' and row['actuate']:
        print('ACCEPTED: eligible for actuation; see NETWORK logs for execution status.', flush=True)
    elif row['outcome'] == 'AMBIGUOUS':
        print('Please repeat/confirm after the refractory interval.', flush=True)


def demo_timeline(args, entries, hold=None):
    """Events as the live recognizers would emit them, for a user who starts
    every listed action at t0 (gesture pose and utterance begin together).
    entries: (source, action, confidence, device); hold: (action, device,
    confidence, keep_ms) for a hand held without a gesture command."""
    t0, items = 10000.0, []
    voice_on = 'voice' in enabled_sources(args)
    has_voice = any(source == 'voice' for source, *_ in entries)
    speech_ms, endpoint_ms = 1000.0, 700.0
    final = t0 + speech_ms + endpoint_ms
    if voice_on:                                     # voice.py heartbeats
        # Idle every 500 ms; 'speaking' as soon as the first active block ends
        # (t0+100), every 300 ms until the FINAL is printed, then idle again.
        times = [t for t in range(int(t0) - 1000, int(t0) + 100, 500)]
        if has_voice:
            times += list(range(int(t0) + 100, int(final) + 11, 300))
            times += list(range(int(final) + 500, int(t0) + 4000, 500))
        else:
            times += list(range(int(t0) + 100, int(t0) + 4000, 500))
        for t in times:
            speaking = has_voice and t0 + 100 <= t < final + 11
            items.append((float(t), 1, 'voice_state', dict(
                event_kind='voice_state', source='voice', command_id=f'vs-{t}', speaking=speaking,
                observed_monotonic_ms=float(t), utterance_start_monotonic_ms=t0 if speaking else None)))
    for i, (source, action, score, device) in enumerate(entries):
        if source == 'gesture':
            stamp = t0 + 300
            items.append((stamp + 10, 2, 'command', dict(
                command_id=f'demo-gesture-{i}', source='gesture', action=action, device_id=device,
                confidence=score, confirmed_monotonic_ms=stamp, capture_monotonic_ms=stamp,
                stable_hold_ms=300.0)))
        else:
            items.append((final + 10, 2, 'command', dict(
                command_id=f'demo-voice-{i}', source='voice', action=action, device_id=device,
                confidence=score, sqi=1.0, recognized_monotonic_ms=final,
                utterance_start_monotonic_ms=t0)))
            if voice_on:                             # idle right after the FINAL
                items.append((final + 11, 3, 'voice_state', dict(
                    event_kind='voice_state', source='voice', command_id='vs-final', speaking=False,
                    observed_monotonic_ms=final + 11)))
    if hold is not None:
        action, device, score, keep_ms = hold
        t = t0 + 300
        while t < t0 + 300 + keep_ms:
            items.append((t, 0, 'gesture_state', dict(
                event_kind='gesture_state', source='gesture', command_id=f'hold-{t}', active=True,
                device_id=device, action=action, confidence=score, observed_monotonic_ms=t,
                confirmed_monotonic_ms=t)))
            t += 150
        items.append((t, 0, 'gesture_state', dict(event_kind='gesture_state', source='gesture',
                                                   command_id=f'hold-{t}', active=False,
                                                   observed_monotonic_ms=t)))
    return t0, sorted(items, key=lambda item: (item[0], item[1]))


def demo_run(arb, t0, items):
    def show(rows):
        for row in rows:
            display_decision(row)
    for t, _, kind, event in items:
        while arb.next_deadline_ms is not None and arb.next_deadline_ms <= t:
            show(arb.flush(arb.next_deadline_ms))
        if kind == 'voice_state':
            arb.update_voice_state(event, t)
        elif kind == 'gesture_state':
            arb.update_gesture_state(event, t)
        else:
            rows, status = arb.submit(event, t)
            print(f"INPUT {event['source']} node={event['device_id']} {event['action']} "
                  f"at +{t - t0:.0f} ms ({status})")
            show(rows)
        show(arb.flush(t))
    while arb.next_deadline_ms is not None:
        show(arb.flush(arb.next_deadline_ms))


def demo(args: argparse.Namespace) -> None:
    # Inputs only; the outcome depends on --policy (fcfs | fusion | priority).
    # The user starts the pose and the utterance together at t0; the gesture
    # command arrives ~0.3 s later, the voice FINAL ~1.7 s later.
    cases = [
        ('Voice only (ON .95)', [('voice', 'ON', .95, 1)]),
        ('Gesture only (ON .90)', [('gesture', 'ON', .90, 1)]),
        ('Agreement (gesture ON .95 + voice ON .95)', [('gesture', 'ON', .95, 1), ('voice', 'ON', .95, 1)]),
        ('Balanced conflict (gesture OFF .95 vs voice ON .95)', [('gesture', 'OFF', .95, 1), ('voice', 'ON', .95, 1)]),
        ('Conflict (gesture OFF .90 vs voice ON .95)', [('gesture', 'OFF', .90, 1), ('voice', 'ON', .95, 1)]),
        ('Weak gesture alone (ON .55)', [('gesture', 'ON', .55, 1)]),
        ('Strong voice vs weak gesture (gesture OFF .65 vs voice ON .99)', [('gesture', 'OFF', .65, 1), ('voice', 'ON', .99, 1)]),
        ('Different devices (gesture OFF dev 2, voice ON dev 1)', [('gesture', 'OFF', .95, 2), ('voice', 'ON', .95, 1)]),
    ]
    print(f'Policy: {describe_policy(args)}; sources: {", ".join(enabled_sources(args))}')
    for name, entries in cases:
        entries = [e for e in entries if e[0] in enabled_sources(args)]
        if not entries:
            continue
        print('\nCASE:', name, flush=True)
        demo_run(build_arbitrator(args), *demo_timeline(args, entries))
    if 'voice' in enabled_sources(args):
        for name, keep_ms in (('hand kept up during the utterance', 2500), ('hand lowered before speaking ends', 600)):
            print(f'\nHELD CASE (thumb OFF .90 held on dev 2, voice ON .99): {name}')
            demo_run(build_arbitrator(args), *demo_timeline(
                args, [('voice', 'ON', .99, 2)], hold=('OFF', 2, .90, keep_ms)))
    print('\nDemo complete. No camera/microphone/packages for testing are required.')


def live(args: argparse.Namespace) -> None:
    (ROOT / "stop.request").unlink(missing_ok=True)
    arb = build_arbitrator(args)
    coalesce = not args.no_coalesce and args.policy != 'fcfs'
    max_age_ms = args.command_max_age_ms if coalesce else None
    sender = None if args.local_only else GatewaySender(
        args.gateway_url, args.gateway_devices, args.gateway_timeout, max_age_ms,
        coalesce=coalesce)
    synced_states = {}
    if sender is not None:
        health = sender.check_health()
        print('GATEWAY HEALTH:', json.dumps(health), flush=True)
        if not args.no_state_sync:
            # Start from the LEDs' real state, not from "unknown" or a stale belief.
            try:
                synced_states = sender.fetch_states()
            except (OSError, ValueError) as exc:
                print(f'WARNING: could not read node states ({exc}); starting with unknown states.',
                      flush=True)
            for device, state in synced_states.items():
                arb.set_device_state(device, state)
            print(f'NODE STATES: {synced_states or "unknown"}', flush=True)
    jobs = [
        ('voice', [sys.executable, '-u', str(ROOT / 'voice.py')]),
        ('gesture', [sys.executable, '-u', str(ROOT / 'gesture.py'), '--camera', str(args.camera)]),
    ]
    jobs = [(source, command) for source, command in jobs
            if args.modality == 'both' or source == args.modality]
    for _, command in jobs:
        if not Path(command[2]).is_file():
            raise FileNotFoundError(f'Missing script: {command[2]}')
    for source, command in jobs:
        if source == 'voice':
            command.extend(['--activity-floor', str(args.voice_activity_floor),
                            '--activity-noise-ratio', str(args.voice_activity_noise_ratio)])
            if args.no_denoise:
                command.append('--no-denoise')
            if args.device is not None:
                command.extend(['--device', str(args.device)])
    session = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_' + uuid.uuid4().hex[:6]
    outdir = args.results_dir.resolve() / ('arbitration_' + session)
    outdir.mkdir(parents=True, exist_ok=False)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings.update(python=sys.executable, calibration='identity_logodds_unvalidated', sqi_default=1,
                    actuator_protocol=PROTOCOL_VERSION,
                    coap_connected=sender is not None, gateway_health_checked=sender is not None,
                    automatic_intent_seals=False, voice_state_waiting=True,
                    sources=list(enabled_sources(args)), sender_coalesce=coalesce,
                    sender_max_age_ms=max_age_ms,
                    synced_states={str(k): v for k, v in synced_states.items()})
    (outdir / 'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    incoming: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue(maxsize=512)
    failure = threading.Event()
    processes: list[tuple[str, subprocess.Popen]] = []
    readers: list[threading.Thread] = []
    last_hold_display = None

    def read_output(source: str, process: subprocess.Popen) -> None:
        try:
            for line in process.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    print(f'[{source}] {line}', flush=True)
                    continue
                if not isinstance(event, dict) or 'command_id' not in event:
                    print(f'[{source}] {line}', flush=True)
                    continue
                try:
                    incoming.put_nowait((source, event))
                except queue.Full:
                    print('ERROR: input queue overflow. Stopping session.', flush=True)
                    failure.set()
                    return
        except Exception as exc:
            print(f'ERROR reading {source}: {exc}', flush=True)
            failure.set()
        finally:
            process.stdout.close()
            # Treat EOF as loss of a modality; cancel rather than act on partial shutdown input.
            failure.set()

    print(f'Arbitration policy: {describe_policy(args)}', flush=True)
    print('Confidences use identity calibration and audio SQI is a heuristic: not validated probabilities.', flush=True)
    print('Log directory:', outdir, flush=True)
    print(f'Held gesture: heartbeat 150ms, TTL={args.held_ttl_ms:g}ms.', flush=True)
    print('LOCAL ONLY.' if sender is None else
          f'GATEWAY {args.gateway_url}; enabled devices={args.gateway_devices}.', flush=True)
    print('Ctrl+C stops recognizers and cancels unsent commands; transmitted requests cannot be recalled.', flush=True)
    try:
        with (outdir / 'events.jsonl').open('w', encoding='utf-8') as log:
            def record(kind: str, payload: dict[str, Any]) -> None:
                row = dict(kind=kind, utc=datetime.now(timezone.utc).isoformat(), logged_monotonic_ms=now_ms(), **payload)
                log.write(json.dumps(row, ensure_ascii=False) + '\n')
                log.flush()

            def consume(rows: list[dict[str, Any]]) -> None:
                for row in rows:
                    record('decision', row)
                    display_decision(row)
                    if row['outcome'] != 'ACCEPT' or not row['actuate']:
                        if row['outcome'] == 'ACCEPT':
                            print(f"NETWORK no_op | node={row['device_id']} already_in_state={row['known_state']}", flush=True)
                        continue
                    if sender is None:
                        record('network_skipped', dict(output_id=row['output_id'], reason='local_only'))
                        continue
                    status, previous = sender.submit(row)
                    record('network_queue', dict(output_id=row['output_id'], device_id=row['device_id'],
                                                  action=row['action'], status=status, queued_ms=now_ms()))
                    print(f"NETWORK {status} | node={row['device_id']} {row['action']}", flush=True)
                    if previous is not None:
                        old = previous['command']
                        record('network_superseded', dict(**old, reason='newer_unsent_command'))
                        arb.acknowledge(old['device_id'], old['command_id'], success=False)
                    if status != 'queued':
                        arb.acknowledge(row['device_id'], row['output_id'], success=False)

            def receive_network_results():
                if sender is None:
                    return
                for result in sender.drain():
                    if result['transport_status'] == 'sent':
                        record('network_sent', result)
                        print(f"NETWORK sent | node={result['device_id']} id={result['command_id']}", flush=True)
                        continue
                    status = result['transport_status']
                    applied = arb.acknowledge(result['device_id'], result['command_id'],
                                              success=status == 'executed')
                    state = (result.get('response') or {}).get('state')
                    if status == 'stale' and applied and state in ('ON', 'OFF'):
                        # Not applied: the node already holds a newer command and
                        # reported its real state, so the arbiter can trust it.
                        arb.set_device_state(result['device_id'], state)
                    result['arbitrator_ack_applied'] = applied
                    record('network_result', result)
                    print(f"NETWORK {status} | node={result['device_id']} seq={result.get('seq')} "
                          f"{result['action']} | ACK applied={applied}"
                          + (f" | node state={state}" if status == 'stale' else ''), flush=True)
                    if status == 'unknown':
                        print(f"Node {result['device_id']} state is now unknown: the next command "
                              f"to it is always sent (no no-op).", flush=True)

            try:
                if sender is not None:
                    sender.start()
                for source, command in jobs:
                    process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                               text=True, encoding='utf-8', errors='replace', bufsize=1)
                    processes.append((source, process))
                    reader = threading.Thread(target=read_output, args=(source, process), daemon=True)
                    readers.append(reader)
                    reader.start()
                while not failure.is_set():
                    if (ROOT / "stop.request").exists():
                        break
                    receive_network_results()
                    exited = [(source, p.returncode) for source, p in processes if p.poll() is not None]
                    if exited:
                        record('session_stop', dict(reason='recognizer_exited', processes=exited))
                        break
                    stamp = now_ms()
                    consume(arb.flush(stamp))
                    deadline = arb.next_deadline_ms
                    timeout = 0.05 if deadline is None else min(0.05, max(0, (deadline-stamp)/1000))
                    if timeout == 0:
                        continue
                    try:
                        source, event = incoming.get(timeout=timeout)
                    except queue.Empty:
                        continue
                    if failure.is_set():
                        record('dropped', dict(event=event, reason='recognizer_stopped'))
                        break
                    stamp = now_ms()
                    if event.get('source') != source:
                        record('invalid', dict(event=event, reason='source_does_not_match_process'))
                        consume(arb.flush(stamp))
                        continue
                    if event.get('event_kind') == 'voice_state':
                        # Speaking/idle: lets the arbiter wait only while an
                        # utterance that may belong to a pending group is in progress.
                        try:
                            status = arb.update_voice_state(event, stamp)
                        except (ValueError, TypeError) as exc:
                            record('invalid_state', dict(event=event, reason=str(exc)))
                            consume(arb.flush(stamp))
                            continue
                        if status == 'changed':
                            record('voice_state', dict(event=event, status=status, received_ms=stamp))
                        consume(arb.flush(stamp))
                        continue
                    if event.get('event_kind') == 'gesture_state':
                        try:
                            status = arb.update_gesture_state(event, stamp)
                        except (ValueError, TypeError) as exc:
                            record('invalid_state', dict(event=event, reason=str(exc)))
                            consume(arb.flush(stamp))
                            continue
                        record('held_state', dict(event=event, status=status, received_ms=stamp))
                        if status in ('refreshed', 'cleared'):
                            display = (event.get('device_id'), event.get('action')) if event['active'] else None
                            if display != last_hold_display:
                                print(f'HOLD ACTIVE node={display[0]} {display[1]}' if display else 'HOLD CLEARED', flush=True)
                                last_hold_display = display
                        consume(arb.flush(stamp))
                        continue
                    # Invalid command input must never prevent due timers from running.
                    consume(arb.flush(stamp))
                    try:
                        rows, status = arb.submit(event, stamp)
                    except (ValueError, TypeError) as exc:
                        record('invalid', dict(event=event, reason=str(exc)))
                        print(f'INVALID INPUT [{source}]: {exc}', flush=True)
                        continue
                    record('input', dict(event=event, status=status, received_ms=stamp))
                    print(f"INPUT {source} node={event['device_id']} {event['action']} "
                          f"score={event['confidence']:.3f} ({status})", flush=True)
                    consume(rows)
            except KeyboardInterrupt:
                record('session_stop', dict(reason='keyboard_interrupt'))
                print('\nStopping...', flush=True)
            finally:
                # Stop recognition immediately, before waiting for the in-flight HTTP request.
                for _, process in processes:
                    if process.poll() is None:
                        process.terminate()
                if sender is not None:
                    cancelled, still_running = sender.close()
                    for item in cancelled:
                        command = item['command']
                        arb.acknowledge(command['device_id'], command['command_id'], success=False)
                        record('network_cancelled', dict(**command, reason='session_stopped'))
                    receive_network_results()
                    record('network_shutdown', dict(inflight_unresolved=still_running))
                for device, group in arb.cancel_pending().items():
                    record('cancelled', dict(device_id=device, reason='session_stopped', **group))
                record('session_end', dict(failure=failure.is_set(), memory=arb.memory_usage,
                                          queued_inputs_discarded=incoming.qsize()))
    finally:
        for _, process in processes:
            if process.poll() is None:
                process.terminate()
        for _, process in processes:
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for reader in readers:
            reader.join(timeout=1)
    print('Session ended. Logs:', outdir, flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modality', choices=('voice','gesture','both'), default='both')
    parser.add_argument('--policy', choices=('fcfs', 'fusion', 'priority'), default='priority',
                        help='fcfs: baseline, no arbitration; fusion: confidence fusion only; '
                             'priority: fusion + --priority-source wins voice/gesture conflicts.')
    parser.add_argument('--priority-source', choices=('gesture', 'voice'), default='gesture',
                        help='Modality that wins a voice/gesture conflict under --policy priority.')
    parser.add_argument('--voice-activity-floor', type=float, default=0.003)
    parser.add_argument('--voice-activity-noise-ratio', type=float, default=2.0)
    parser.add_argument('--no-denoise', action='store_true', help='Bypass audio filter/gate for comparison; activity checks remain.')
    parser.add_argument('--demo', action='store_true', help='Synthetic inputs; no hardware or pytest.')
    parser.add_argument('--device', type=int, help='Microphone index for voice.py')
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--conflict-margin-logodds', type=float, default=.60,
                        help='Minimum |net log-odds| for the stronger side to win a voice/gesture conflict.')
    parser.add_argument('--window-ms', type=float, default=300)
    parser.add_argument('--refractory-ms', type=float, default=500)
    parser.add_argument('--accept-threshold', type=float, default=.75)
    parser.add_argument('--reject-threshold', type=float, default=.60)
    parser.add_argument('--voice-latency-ms', type=float, default=700)
    parser.add_argument('--gesture-latency-ms', type=float, default=300)
    parser.add_argument('--voice-lateness-ms', type=float, default=4000,
                        help='Max delay from utterance START to arrival of its FINAL (speech + endpointing).')
    parser.add_argument('--gesture-lateness-ms', type=float, default=450,
                        help='Max delay from stable pose START to arrival (measured 326-400 ms).')
    parser.add_argument('--held-ttl-ms', type=float, default=450)
    parser.add_argument('--max-confidence', type=float, default=.99,
                        help='Cap on any single recognizer score (Vosk often reports 1.000).')
    parser.add_argument('--priority-fallback', action='store_true',
                        help='policy priority: if the priority modality wins a conflict but is below '
                             '--accept-threshold, decide by fusion instead of AMBIGUOUS.')
    parser.add_argument('--results-dir', type=Path, default=ROOT.parent / 'results')
    parser.add_argument('--gateway-url', default='http://192.168.81.128:8000')
    parser.add_argument('--gateway-devices', type=int, nargs='+', choices=(1, 2, 3), default=[1, 2, 3])
    parser.add_argument('--gateway-timeout', type=float, default=15.0,
                        help='HTTP timeout; must exceed the gateway --coap-timeout by >= 2 s.')
    parser.add_argument('--command-max-age-ms', type=float, default=1500.0,
                        help='Maximum age since arbitration decision before starting HTTP send '
                             '(not applied without coalescing, e.g. --policy fcfs).')
    parser.add_argument('--no-coalesce', action='store_true',
                        help='Send every decision in order, even if a newer one is waiting '
                             '(always on for --policy fcfs).')
    parser.add_argument('--no-state-sync', action='store_true',
                        help='Do not read the LEDs\' real state from the gateway at startup.')
    parser.add_argument('--local-only', action='store_true', help='Recognize/arbitrate without network actuation.')
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if not 0 < args.voice_activity_floor <= 1 or not 1 < args.voice_activity_noise_ratio < float('inf'):
        parser.error('Invalid voice activity floor / noise ratio')
    if not 12 <= args.gateway_timeout <= 100:
        parser.error('--gateway-timeout must be between 12 and 100 seconds')
    if not 0 < args.command_max_age_ms < 60000:
        parser.error('--command-max-age-ms must be between 0 and 60000')
    build_arbitrator(args)  # Validate before creating logs or opening camera/microphone.
    if args.demo:
        demo(args)
    else:
        live(args)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nStopped.')
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
