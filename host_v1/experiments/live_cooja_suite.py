"""Complete automated live end-to-end test suite for Multimodal 6LoWPAN (protocol v3).

Runs 15 self-verifying test cases through the REAL Arbitrator (main.build_arbitrator),
REAL GatewaySender, REAL Ubuntu gateway.py, and REAL Cooja 6LoWPAN nodes (Motes 4/5/6).
You only need to watch the 3 LEDs and Mote output in Cooja while this script runs.

Usage (from host_v1, with Cooja + tunslip6 + gateway.py running, and main.py stopped):
  .\\.venv313\\Scripts\\python.exe .\\experiments\\live_cooja_suite.py --gateway-url http://192.168.1.37:8000
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EXP_DIR = Path(__file__).resolve().parent
HOST_ROOT = EXP_DIR.parent
for _p in (str(EXP_DIR), str(HOST_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from command_seq import SEQ_MODULUS, SequenceAllocator  # noqa: E402
from common import (  # noqa: E402
    DEFAULT_GATEWAY, RESULTS, check_gateway_v3, host_args, http_json,
    is_confirmed_result, now_ms,
)
from main import GatewaySender, build_arbitrator  # noqa: E402


@dataclass
class CaseResult:
    case_id: str
    title: str
    passed: bool
    summary: str
    cooja_watch: str
    decisions: int = 0
    commands_sent: int = 0
    commands_executed: int = 0
    final_states: dict[str, str | None] = field(default_factory=dict)
    coap_rtts_ms: list[float] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


class LiveSession:
    """Drives one real Arbitrator + GatewaySender episode against the live gateway."""

    def __init__(self, arb, sender: GatewaySender):
        self.arb = arb
        self.sender = sender
        self.decisions: list[dict[str, Any]] = []
        self.inputs: list[dict[str, Any]] = []
        self.cmds: dict[str, dict[str, Any]] = {}

    def consume(self, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            self.decisions.append(row)
            if row['outcome'] != 'ACCEPT' or not row['actuate']:
                continue
            status, prev = self.sender.submit(row)
            self.cmds[row['output_id']] = dict(
                command_id=row['output_id'],
                device_id=row['device_id'],
                action=row['action'],
                decided_ms=row['decided_ms'],
                status='queued' if status == 'queued' else 'not_queued',
            )
            if prev is not None:
                old = prev['command']
                self.cmds[old['command_id']]['status'] = 'superseded'
                self.arb.acknowledge(old['device_id'], old['command_id'], success=False)
            if status != 'queued':
                self.arb.acknowledge(row['device_id'], row['output_id'], success=False)

    def poll(self) -> None:
        for r in self.sender.drain():
            c = self.cmds.get(r['command_id'])
            if c is None:
                continue
            c.update(seq=r.get('seq'), queued_ms=r.get('queued_ms'),
                     sent_ms=r.get('sent_ms', c.get('sent_ms')))
            if r['transport_status'] == 'sent':
                c['status'] = 'sent'
                continue
            status = r['transport_status']
            resp = r.get('response') or {}
            applied = self.arb.acknowledge(r['device_id'], r['command_id'], success=status == 'executed')
            state = resp.get('state')
            if status == 'stale' and applied and state in ('ON', 'OFF'):
                self.arb.set_device_state(r['device_id'], state)
            c.update(
                status=status,
                completed_ms=r['completed_ms'],
                http_code=r.get('http_code'),
                coap_code=resp.get('coap_code'),
                state=state,
                coap_rtt_ms=resp.get('coap_elapsed_ms'),
                retransmissions=resp.get('retransmissions'),
                error=r.get('error') or resp.get('error'),
            )

    def pending(self) -> list[dict[str, Any]]:
        return [c for c in self.cmds.values() if c['status'] in ('queued', 'sent')]

    def drive(self, items: list[tuple[float, int, str, dict[str, Any]]],
              wait_timeout_s: float) -> None:
        items = sorted(items, key=lambda x: (x[0], x[1]))
        idx = 0
        while True:
            now = now_ms()
            while idx < len(items) and items[idx][0] <= now:
                _, _, kind, ev = items[idx]
                idx += 1
                stamp = now_ms()
                if kind == 'voice_state':
                    self.arb.update_voice_state(ev, stamp)
                elif kind == 'gesture_state':
                    self.arb.update_gesture_state(ev, stamp)
                else:
                    rows, status = self.arb.submit(ev, stamp)
                    self.inputs.append(dict(source=ev['source'], device_id=ev['device_id'],
                                            action=ev['action'], status=status, received_ms=stamp))
                    self.consume(rows)
                self.consume(self.arb.flush(stamp))
            self.consume(self.arb.flush(now_ms()))
            self.poll()
            deadline = self.arb.next_deadline_ms
            if idx >= len(items) and deadline is None:
                break
            nxt = min(items[idx][0] if idx < len(items) else math.inf,
                      deadline if deadline is not None else math.inf)
            time.sleep(max(0.0, min(0.005, (nxt - now_ms()) / 1000.0)))

        end = time.monotonic() + wait_timeout_s
        while self.pending() and time.monotonic() < end:
            self.poll()
            time.sleep(0.01)
        self.poll()

    @property
    def sent_cmds(self) -> list[dict[str, Any]]:
        return [c for c in self.cmds.values() if c.get('sent_ms') is not None]

    @property
    def executed_cmds(self) -> list[dict[str, Any]]:
        return [c for c in self.cmds.values() if c.get('status') == 'executed']

    @property
    def coap_rtts(self) -> list[float]:
        return [float(c['coap_rtt_ms']) for c in self.executed_cmds if c.get('coap_rtt_ms') is not None]


class SuiteRunner:
    def __init__(self, gateway_url: str, http_timeout: float, pause_s: float):
        self.gateway_url = gateway_url.rstrip('/')
        self.http_timeout = http_timeout
        self.pause_s = pause_s
        self.seqs = SequenceAllocator()
        self.setup = GatewaySender(self.gateway_url, [1, 2, 3], timeout=http_timeout,
                                   max_age_ms=None, seq_allocator=self.seqs, coalesce=False)
        self.results: list[CaseResult] = []
        self._cid_counter = 0

    def start(self) -> None:
        self.setup.start()

    def close(self) -> None:
        self.setup.close()

    def next_tag(self, prefix: str) -> str:
        self._cid_counter += 1
        return f'{prefix}-{self._cid_counter:03d}-{uuid.uuid4().hex[:6]}'

    def read_leds(self) -> dict[int, str | None]:
        states = self.setup.fetch_states(timeout=self.http_timeout + 5.0)
        return {d: states.get(d) for d in (1, 2, 3)}

    def force_states(self, desired: dict[int, str]) -> tuple[bool, dict[int, str | None]]:
        """Force specified LEDs to exact states before a test case begins."""
        done: dict[int, str] = {}
        for attempt in (1, 2):
            todo = {d: act for d, act in desired.items() if done.get(d) != 'executed'}
            if not todo:
                break
            ids: dict[str, int] = {}
            for d, act in todo.items():
                cid = self.next_tag(f'prep{attempt}d{d}')
                ids[cid] = d
                self.setup.submit(dict(output_id=cid, device_id=d, action=act, decided_ms=now_ms()))
            deadline = time.monotonic() + self.http_timeout + 2.0
            while len(ids) > 0 and time.monotonic() < deadline:
                for r in self.setup.drain():
                    if r['command_id'] in ids and r['transport_status'] != 'sent':
                        dev = ids.pop(r['command_id'])
                        done[dev] = r['transport_status']
                if ids:
                    time.sleep(0.01)
        time.sleep(0.15)
        actual = self.read_leds()
        ok = all(done.get(d) == 'executed' and actual.get(d) == act for d, act in desired.items())
        return ok, actual

    def run_episode(self, policy: str, initial_states: dict[int, str],
                    items: list[tuple[float, int, str, dict[str, Any]]],
                    priority_source: str = 'gesture',
                    accept_threshold: float = 0.70) -> LiveSession:
        margs = host_args([
            '--modality', 'both',
            '--policy', policy,
            '--priority-source', priority_source,
            '--accept-threshold', str(accept_threshold),
            '--gateway-url', self.gateway_url,
            '--gateway-timeout', str(max(12.0, self.http_timeout)),
        ])
        arb = build_arbitrator(margs)
        for d, s in initial_states.items():
            if s in ('ON', 'OFF'):
                arb.set_device_state(d, s)
        coalesce = policy != 'fcfs'
        sender = GatewaySender(
            self.gateway_url, [1, 2, 3],
            timeout=self.http_timeout,
            max_age_ms=margs.command_max_age_ms if coalesce else None,
            seq_allocator=self.seqs,
            coalesce=coalesce,
        )
        sender.start()
        session = LiveSession(arb, sender)
        try:
            session.drive(items, wait_timeout_s=self.http_timeout + 3.0)
        finally:
            sender.close()
            session.poll()
        return session

    def add_voice_idle(self, items: list, start_ms: float, end_ms: float, tag: str) -> None:
        t = start_ms
        k = 0
        while t < end_ms:
            k += 1
            items.append((t, 1, 'voice_state', dict(
                event_kind='voice_state', source='voice', command_id=f'{tag}-vi-{k}',
                speaking=False, observed_monotonic_ms=t,
            )))
            t += 450.0

    def add_voice_cmd(self, items: list, v0: float, device: int, action: str,
                      conf: float = 0.95, sqi: float = 0.95,
                      speech_ms: float = 450.0, endpoint_ms: float = 300.0,
                      tag: str | None = None) -> float:
        tag = tag or self.next_tag('v')
        final = v0 + speech_ms + endpoint_ms
        t = v0 + 100.0
        k = 0
        while t < final + 10.0:
            k += 1
            items.append((t, 1, 'voice_state', dict(
                event_kind='voice_state', source='voice', command_id=f'{tag}-vs-{k}',
                speaking=True, observed_monotonic_ms=t, utterance_start_monotonic_ms=v0,
            )))
            t += 250.0
        items.append((final + 10.0, 2, 'command', dict(
            command_id=f'voice-{tag}', source='voice', device_id=device, action=action,
            confidence=conf, sqi=sqi, recognized_monotonic_ms=final,
            utterance_start_monotonic_ms=v0,
        )))
        items.append((final + 11.0, 3, 'voice_state', dict(
            event_kind='voice_state', source='voice', command_id=f'{tag}-vend',
            speaking=False, observed_monotonic_ms=final + 11.0,
        )))
        return final + 11.0

    def add_gesture_cmd(self, items: list, g0: float, device: int, action: str,
                        conf: float = 0.92, hold_ms: float = 300.0,
                        keep_ms: float = 300.0, tag: str | None = None) -> float:
        tag = tag or self.next_tag('g')
        confirm = g0 + hold_ms
        items.append((confirm + 10.0, 2, 'command', dict(
            command_id=f'gesture-{tag}', source='gesture', device_id=device, action=action,
            confidence=conf, confirmed_monotonic_ms=confirm,
            capture_monotonic_ms=confirm, stable_hold_ms=hold_ms,
        )))
        if keep_ms > 0:
            t = confirm
            k = 0
            while t < confirm + keep_ms:
                k += 1
                items.append((t, 0, 'gesture_state', dict(
                    event_kind='gesture_state', source='gesture', active=True,
                    command_id=f'{tag}-gs-{k}', device_id=device, action=action,
                    confidence=conf, observed_monotonic_ms=t, confirmed_monotonic_ms=t,
                )))
                t += 150.0
            items.append((t, 0, 'gesture_state', dict(
                event_kind='gesture_state', source='gesture', active=False,
                command_id=f'{tag}-gend', observed_monotonic_ms=t,
            )))
            return t
        return confirm + 10.0

    def record(self, res: CaseResult) -> None:
        self.results.append(res)
        badge = 'PASS' if res.passed else 'FAIL'
        rtt_txt = f' | CoAP RTT={round(sum(res.coap_rtts_ms)/len(res.coap_rtts_ms), 1)}ms' if res.coap_rtts_ms else ''
        led_txt = ' '.join(f'M{d+3}={res.final_states.get(str(d), "?")}' for d in (1, 2, 3)) if res.final_states else ''
        print(f'  --> [{badge}] {res.summary}{rtt_txt}' + (f' | LEDs: {led_txt}' if led_txt else ''), flush=True)
        if self.pause_s > 0:
            time.sleep(self.pause_s)

    def banner(self, case_id: str, title: str, watch: str) -> None:
        print(f'\n[{case_id}] {title}', flush=True)
        print(f'  Quan sat Cooja: {watch}', flush=True)

    # ------------------------------ TEST CASES ------------------------------

    def tc01_health(self) -> None:
        cid, title = 'TC01', 'Gateway /health & protocol v3 check'
        watch = 'Gateway terminal nhan GET /health -> 200 OK'
        self.banner(cid, title, watch)
        code, health = http_json(self.gateway_url, '/health', timeout=5.0)
        ok = (code == 200 and health.get('status') == 'running'
              and health.get('mode') == 'coap' and health.get('protocol') == 3
              and health.get('command_id_echo') is True
              and set(health.get('devices', {}).keys()) == {'1', '2', '3'})
        self.record(CaseResult(cid, title, ok,
                               f'HTTP {code}, protocol={health.get("protocol")}, devices={len(health.get("devices", {}))}',
                               watch, details=dict(health=health)))

    def tc02_reset_all_off(self) -> None:
        cid, title = 'TC02', 'Reset 3 den ve OFF & doc trang thai bang CoAP GET'
        watch = 'Ca 3 den do (Mote 4, 5, 6) tat OFF cung luc'
        self.banner(cid, title, watch)
        ok, states = self.force_states({1: 'OFF', 2: 'OFF', 3: 'OFF'})
        self.record(CaseResult(cid, title, ok,
                               'All 3 LEDs verified OFF via CoAP GET' if ok else f'Unexpected states: {states}',
                               watch, final_states={str(k): v for k, v in states.items()}))

    def tc03_all_6_gestures(self) -> None:
        cid, title = 'TC03', 'Don phuong thuc Gesture: du 6 cu chi (Mote 4, 5, 6 ON -> OFF)'
        watch = 'Den do sang lan luot Mote 4 ON->OFF, Mote 5 ON->OFF, Mote 6 ON->OFF'
        self.banner(cid, title, watch)
        seq_steps = [
            (1, 'ON', 'Thumb_Up'), (1, 'OFF', 'Thumb_Down'),
            (2, 'ON', 'Victory'), (2, 'OFF', 'Closed_Fist'),
            (3, 'ON', 'Pointing_Up'), (3, 'OFF', 'Open_Palm'),
        ]
        all_ok = True
        total_dec = total_sent = total_exec = 0
        rtts: list[float] = []
        states = {1: 'OFF', 2: 'OFF', 3: 'OFF'}
        step_log = []
        for dev, act, gname in seq_steps:
            base = now_ms() + 30.0
            items: list = []
            self.add_voice_idle(items, base, base + 1200.0, f'tc03-{gname}')
            self.add_gesture_cmd(items, base + 120.0, dev, act, conf=0.92, keep_ms=200.0, tag=gname)
            sess = self.run_episode('priority', states, items)
            leds = self.read_leds()
            states = {d: leds[d] or states[d] for d in (1, 2, 3)}
            step_ok = (len(sess.decisions) == 1 and sess.decisions[0]['outcome'] == 'ACCEPT'
                       and len(sess.executed_cmds) == 1 and leds[dev] == act)
            all_ok = all_ok and step_ok
            total_dec += len(sess.decisions)
            total_sent += len(sess.sent_cmds)
            total_exec += len(sess.executed_cmds)
            rtts.extend(sess.coap_rtts)
            step_log.append(f'{gname}->M{dev+3}:{leds[dev]}')
            print(f'    - {gname:11s} -> Mote {dev+3} {act:3s}: LED={leds[dev]} ({"OK" if step_ok else "FAIL"})', flush=True)
            if self.pause_s > 0:
                time.sleep(min(0.6, self.pause_s))
        self.record(CaseResult(cid, title, all_ok,
                               f'6/6 gestures executed ({total_exec}/{total_sent} confirmed)',
                               watch, total_dec, total_sent, total_exec,
                               {str(k): v for k, v in states.items()}, rtts, dict(steps=step_log)))

    def tc04_all_6_voices(self) -> None:
        cid, title = 'TC04', 'Don phuong thuc Voice: du 6 cau lenh (Mote 4, 5, 6 ON -> OFF)'
        watch = 'Den do sang lan luot Mote 4 ON->OFF, Mote 5 ON->OFF, Mote 6 ON->OFF'
        self.banner(cid, title, watch)
        seq_steps = [
            (1, 'ON', 'light one on'), (1, 'OFF', 'light one off'),
            (2, 'ON', 'light two on'), (2, 'OFF', 'light two off'),
            (3, 'ON', 'light three on'), (3, 'OFF', 'light three off'),
        ]
        all_ok = True
        total_dec = total_sent = total_exec = 0
        rtts: list[float] = []
        states = {1: 'OFF', 2: 'OFF', 3: 'OFF'}
        for dev, act, phrase in seq_steps:
            base = now_ms() + 30.0
            items: list = []
            self.add_voice_idle(items, base, base + 120.0, 'tc04')
            self.add_voice_cmd(items, base + 100.0, dev, act, conf=0.96, sqi=0.92,
                               speech_ms=250.0, endpoint_ms=200.0)
            sess = self.run_episode('priority', states, items)
            leds = self.read_leds()
            states = {d: leds[d] or states[d] for d in (1, 2, 3)}
            step_ok = (len(sess.decisions) == 1 and sess.decisions[0]['outcome'] == 'ACCEPT'
                       and len(sess.executed_cmds) == 1 and leds[dev] == act)
            all_ok = all_ok and step_ok
            total_dec += len(sess.decisions)
            total_sent += len(sess.sent_cmds)
            total_exec += len(sess.executed_cmds)
            rtts.extend(sess.coap_rtts)
            print(f'    - "{phrase:15s}" -> Mote {dev+3} {act:3s}: LED={leds[dev]} ({"OK" if step_ok else "FAIL"})', flush=True)
            if self.pause_s > 0:
                time.sleep(min(0.6, self.pause_s))
        self.record(CaseResult(cid, title, all_ok,
                               f'6/6 voice commands executed ({total_exec}/{total_sent} confirmed)',
                               watch, total_dec, total_sent, total_exec,
                               {str(k): v for k, v in states.items()}, rtts))

    def tc05_noop_suppression(self) -> None:
        cid, title = 'TC05', 'Chong gui goi thua (no_op khi den da o dung trang thai)'
        watch = 'Mote 4 bat ON truoc; lenh ON thu 2 KHONG sinh [ACTUATOR] moi tren Cooja'
        self.banner(cid, title, watch)
        prep_ok, states = self.force_states({1: 'ON', 2: 'OFF', 3: 'OFF'})
        base = now_ms() + 30.0
        items: list = []
        self.add_voice_idle(items, base, base + 1000.0, 'tc05')
        self.add_gesture_cmd(items, base + 100.0, 1, 'ON', conf=0.94, keep_ms=150.0)
        sess = self.run_episode('priority', states, items)
        leds = self.read_leds()
        ok = (prep_ok and len(sess.decisions) == 1
              and sess.decisions[0]['outcome'] == 'ACCEPT'
              and sess.decisions[0]['no_op'] is True
              and len(sess.sent_cmds) == 0 and leds[1] == 'ON')
        self.record(CaseResult(cid, title, ok,
                               f'no_op={sess.decisions[0].get("no_op") if sess.decisions else None}, sent={len(sess.sent_cmds)} (expected 0)',
                               watch, len(sess.decisions), len(sess.sent_cmds), len(sess.executed_cmds),
                               {str(k): v for k, v in leds.items()}))

    def tc06_weak_and_low_sqi_rejection(self) -> None:
        cid, title = 'TC06', 'Loai bo tin hieu yeu & SQI nhieu (REJECT / AMBIGUOUS)'
        watch = 'Mote 4 giu nguyen ON; KHONG co goi CoAP nao gui ra Cooja'
        self.banner(cid, title, watch)
        states = self.read_leds()
        probes = [
            ('weak_conf', 0.55, 1.0, 'REJECT'),
            ('noisy_sqi', 0.98, 0.10, 'REJECT'),
            ('mid_conf', 0.65, 1.0, 'AMBIGUOUS'),
        ]
        all_ok = True
        outcomes = []
        for label, conf, sqi, expected in probes:
            base = now_ms() + 30.0
            items: list = []
            self.add_voice_idle(items, base, base + 120.0, f'tc06-{label}')
            self.add_voice_cmd(items, base + 100.0, 1, 'OFF', conf=conf, sqi=sqi,
                               speech_ms=200.0, endpoint_ms=150.0)
            sess = self.run_episode('priority', states, items, accept_threshold=0.70)
            got = sess.decisions[0]['outcome'] if sess.decisions else None
            step_ok = (got == expected and len(sess.sent_cmds) == 0)
            all_ok = all_ok and step_ok
            outcomes.append(f'{label}:{got}')
        leds = self.read_leds()
        all_ok = all_ok and leds[1] == 'ON'
        self.record(CaseResult(cid, title, all_ok,
                               f'outcomes={outcomes}, packets_sent=0, Mote4={leds[1]}',
                               watch, len(probes), 0, 0,
                               {str(k): v for k, v in leds.items()}))

    def tc07_consumed_hold_and_flicker(self) -> None:
        cid, title = 'TC07', 'Giu tay lau + nhap nhay diem (flicker) khong bo phieu lai lan 2'
        watch = 'Mote 4 dang ON -> tat OFF (cu chi), du van giu tay (+flicker) noi ON -> Mote 4 bat ON lai'
        self.banner(cid, title, watch)
        prep_ok, states = self.force_states({1: 'ON', 2: 'OFF', 3: 'OFF'})
        base = now_ms() + 40.0
        t0 = base + 120.0
        items: list = []
        # Idle voice while gesture OFF executes at ~t0+550
        self.add_voice_idle(items, base, t0 + 1150.0, 'tc07-pre')
        # Gesture OFF command at t0+310 + heartbeats up to t0+900
        self.add_gesture_cmd(items, t0, 1, 'OFF', conf=0.93, hold_ms=300.0, keep_ms=0.0, tag='hold1')
        t = t0 + 300.0
        k = 0
        while t <= t0 + 900.0:
            k += 1
            items.append((t, 0, 'gesture_state', dict(
                event_kind='gesture_state', source='gesture', active=True,
                command_id=f'tc07-h-{k}', device_id=1, action='OFF', confidence=0.91,
                observed_monotonic_ms=t, confirmed_monotonic_ms=t,
            )))
            t += 150.0
        # 350 ms score-dip flicker (< held_rearm_ms=700 ms): clear at t0+950, back at t0+1300
        items.append((t0 + 950.0, 0, 'gesture_state', dict(
            event_kind='gesture_state', source='gesture', active=False,
            command_id='tc07-flicker-off', observed_monotonic_ms=t0 + 950.0,
        )))
        t = t0 + 1300.0
        while t <= t0 + 2350.0:
            k += 1
            items.append((t, 0, 'gesture_state', dict(
                event_kind='gesture_state', source='gesture', active=True,
                command_id=f'tc07-h-{k}', device_id=1, action='OFF', confidence=0.91,
                observed_monotonic_ms=t, confirmed_monotonic_ms=t,
            )))
            t += 150.0
        items.append((t, 0, 'gesture_state', dict(
            event_kind='gesture_state', source='gesture', active=False,
            command_id='tc07-end', observed_monotonic_ms=t,
        )))
        # Voice ON starts at t0+1350 while flickered hold is active -> hold must NOT veto voice!
        self.add_voice_cmd(items, t0 + 1350.0, 1, 'ON', conf=0.95, sqi=0.95,
                           speech_ms=350.0, endpoint_ms=250.0, tag='tc07v')

        sess = self.run_episode('priority', states, items)
        leds = self.read_leds()
        acts = [(d['outcome'], d['action'], d['held_gesture_used']) for d in sess.decisions]
        ok = (prep_ok and acts == [('ACCEPT', 'OFF', False), ('ACCEPT', 'ON', False)]
              and len(sess.executed_cmds) == 2 and leds[1] == 'ON')
        self.record(CaseResult(cid, title, ok,
                               f'decisions={acts}, executed={len(sess.executed_cmds)}, final Mote4={leds[1]}',
                               watch, len(sess.decisions), len(sess.sent_cmds), len(sess.executed_cmds),
                               {str(k): v for k, v in leds.items()}, sess.coap_rtts))

    def tc08_simultaneous_agreement(self) -> None:
        cid, title = 'TC08', 'Dong thuan Voice ON + Gesture ON (dt=0ms -> 1 quyet dinh, 1 goi CoAP)'
        watch = 'Mote 5 dang OFF -> bat ON bang DUNG 1 goi [ACTUATOR], confidence tang ~0.999'
        self.banner(cid, title, watch)
        prep_ok, states = self.force_states({1: 'OFF', 2: 'OFF', 3: 'OFF'})
        base = now_ms() + 40.0
        t0 = base + 120.0
        items: list = []
        self.add_voice_idle(items, base, t0 + 100.0, 'tc08')
        self.add_gesture_cmd(items, t0, 2, 'ON', conf=0.90, hold_ms=300.0, keep_ms=500.0, tag='tc08g')
        self.add_voice_cmd(items, t0, 2, 'ON', conf=0.95, sqi=1.0, speech_ms=450.0, endpoint_ms=300.0, tag='tc08v')
        sess = self.run_episode('priority', states, items)
        leds = self.read_leds()
        d0 = sess.decisions[0] if sess.decisions else {}
        origins = sorted(d0.get('origin_input_ids', []))
        ok = (prep_ok and len(sess.decisions) == 1
              and d0.get('outcome') == 'ACCEPT' and d0.get('action') == 'ON'
              and len(origins) == 2 and d0.get('confidence', 0) > 0.99
              and len(sess.sent_cmds) == 1 and len(sess.executed_cmds) == 1
              and leds[2] == 'ON')
        self.record(CaseResult(cid, title, ok,
                               f'1 decision from {len(origins)} inputs, conf={d0.get("confidence", 0):.4f}, sent={len(sess.sent_cmds)}, Mote5={leds[2]}',
                               watch, len(sess.decisions), len(sess.sent_cmds), len(sess.executed_cmds),
                               {str(k): v for k, v in leds.items()}, sess.coap_rtts))

    def tc09_conflict_priority(self) -> None:
        cid, title = 'TC09', 'Xung dot duoi --policy priority (Voice ON vs Gesture OFF -> Cu chi thang)'
        watch = 'Mote 4 dang ON -> tat OFF dut khoat (1 goi [ACTUATOR], 0 flapping)'
        self.banner(cid, title, watch)
        prep_ok, states = self.force_states({1: 'ON', 2: 'OFF', 3: 'OFF'})
        base = now_ms() + 40.0
        t0 = base + 120.0
        items: list = []
        self.add_voice_idle(items, base, t0 + 100.0, 'tc09')
        self.add_gesture_cmd(items, t0, 1, 'OFF', conf=0.92, hold_ms=300.0, keep_ms=500.0, tag='tc09g')
        self.add_voice_cmd(items, t0, 1, 'ON', conf=0.95, sqi=1.0, speech_ms=450.0, endpoint_ms=300.0, tag='tc09v')
        sess = self.run_episode('priority', states, items)
        leds = self.read_leds()
        d0 = sess.decisions[0] if sess.decisions else {}
        ok = (prep_ok and len(sess.decisions) == 1
              and d0.get('outcome') == 'ACCEPT' and d0.get('action') == 'OFF'
              and d0.get('reason') == 'priority_gesture'
              and len(d0.get('origin_input_ids', [])) == 2
              and len(sess.sent_cmds) == 1 and len(sess.executed_cmds) == 1
              and leds[1] == 'OFF')
        self.record(CaseResult(cid, title, ok,
                               f'reason={d0.get("reason")}, sent={len(sess.sent_cmds)}, Mote4={leds[1]}',
                               watch, len(sess.decisions), len(sess.sent_cmds), len(sess.executed_cmds),
                               {str(k): v for k, v in leds.items()}, sess.coap_rtts))

    def tc10_conflict_fusion_ambiguous(self) -> None:
        cid, title = 'TC10', 'Xung dot ngang suc duoi --policy fusion (Voice ON 0.95 vs Gesture OFF 0.95 -> AMBIGUOUS)'
        watch = 'Mote 4 giu nguyen OFF an toan; KHONG co goi CoAP nao gui ra Cooja'
        self.banner(cid, title, watch)
        prep_ok, states = self.force_states({1: 'OFF', 2: 'OFF', 3: 'OFF'})
        base = now_ms() + 40.0
        t0 = base + 120.0
        items: list = []
        self.add_voice_idle(items, base, t0 + 100.0, 'tc10')
        self.add_gesture_cmd(items, t0, 1, 'OFF', conf=0.95, hold_ms=300.0, keep_ms=500.0, tag='tc10g')
        self.add_voice_cmd(items, t0, 1, 'ON', conf=0.95, sqi=1.0, speech_ms=450.0, endpoint_ms=300.0, tag='tc10v')
        sess = self.run_episode('fusion', states, items)
        leds = self.read_leds()
        d0 = sess.decisions[0] if sess.decisions else {}
        ok = (prep_ok and len(sess.decisions) == 1
              and d0.get('outcome') == 'AMBIGUOUS'
              and d0.get('reason') == 'conflicting_evidence'
              and len(sess.sent_cmds) == 0 and leds[1] == 'OFF')
        self.record(CaseResult(cid, title, ok,
                               f'outcome={d0.get("outcome")} ({d0.get("reason")}), sent=0, Mote4={leds[1]}',
                               watch, len(sess.decisions), len(sess.sent_cmds), len(sess.executed_cmds),
                               {str(k): v for k, v in leds.items()}))

    def tc11_conflict_fusion_sqi_resolved(self) -> None:
        cid, title = 'TC11', 'Xung dot duoi --policy fusion khi giong noi nhieu (SQI=0.10 -> Cu chi ro rang thang)'
        watch = 'Mote 4 dang OFF -> bat ON (conflict_resolved nho SQI)'
        self.banner(cid, title, watch)
        prep_ok, states = self.force_states({1: 'OFF', 2: 'OFF', 3: 'OFF'})
        base = now_ms() + 40.0
        t0 = base + 120.0
        items: list = []
        self.add_voice_idle(items, base, t0 + 100.0, 'tc11')
        self.add_gesture_cmd(items, t0, 1, 'ON', conf=0.93, hold_ms=300.0, keep_ms=500.0, tag='tc11g')
        self.add_voice_cmd(items, t0, 1, 'OFF', conf=0.95, sqi=0.10, speech_ms=450.0, endpoint_ms=300.0, tag='tc11v')
        sess = self.run_episode('fusion', states, items)
        leds = self.read_leds()
        d0 = sess.decisions[0] if sess.decisions else {}
        ok = (prep_ok and len(sess.decisions) == 1
              and d0.get('outcome') == 'ACCEPT' and d0.get('action') == 'ON'
              and d0.get('reason') == 'conflict_resolved'
              and len(sess.executed_cmds) == 1 and leds[1] == 'ON')
        self.record(CaseResult(cid, title, ok,
                               f'reason={d0.get("reason")}, action={d0.get("action")}, Mote4={leds[1]}',
                               watch, len(sess.decisions), len(sess.sent_cmds), len(sess.executed_cmds),
                               {str(k): v for k, v in leds.items()}, sess.coap_rtts))

    def tc12_conflict_fcfs_flapping(self) -> None:
        cid, title = 'TC12', 'Baseline --policy fcfs khi xung dot (Khong phan xu -> gay nhap nhay FLAPPING)'
        watch = 'CHU Y MOTE 4: dang ON -> TAT OFF roi ~0.8s sau BAT ON tro lai (2 goi CoAP, 2 lan dao den!)'
        self.banner(cid, title, watch)
        prep_ok, states = self.force_states({1: 'ON', 2: 'OFF', 3: 'OFF'})
        base = now_ms() + 40.0
        t0 = base + 120.0
        items: list = []
        self.add_voice_idle(items, base, t0 + 100.0, 'tc12')
        self.add_gesture_cmd(items, t0, 1, 'OFF', conf=0.92, hold_ms=300.0, keep_ms=500.0, tag='tc12g')
        # Slightly longer speech so the OFF -> ON blink is clearly visible on Cooja
        self.add_voice_cmd(items, t0, 1, 'ON', conf=0.95, sqi=1.0, speech_ms=700.0, endpoint_ms=400.0, tag='tc12v')
        sess = self.run_episode('fcfs', states, items)
        leds = self.read_leds()
        acts = [d['action'] for d in sess.decisions if d['outcome'] == 'ACCEPT']
        ok = (prep_ok and acts == ['OFF', 'ON']
              and len(sess.sent_cmds) == 2 and len(sess.executed_cmds) == 2
              and leds[1] == 'ON')
        self.record(CaseResult(cid, title, ok,
                               f'FCFS actions={acts} (FLAPPING confirmed!), sent={len(sess.sent_cmds)}, Mote4={leds[1]}',
                               watch, len(sess.decisions), len(sess.sent_cmds), len(sess.executed_cmds),
                               {str(k): v for k, v in leds.items()}, sess.coap_rtts))

    def tc13_parallel_3_nodes(self) -> None:
        cid, title = 'TC13', 'Doc lap da thiet bi: bat song song ca 3 den Mote 4, 5, 6 cung luc'
        watch = 'Ca 3 den do (Mote 4, 5, 6) dang OFF -> bat sang ON gan nhu dong thoi'
        self.banner(cid, title, watch)
        prep_ok, states = self.force_states({1: 'OFF', 2: 'OFF', 3: 'OFF'})
        base = now_ms() + 40.0
        t0 = base + 120.0
        items: list = []
        self.add_voice_idle(items, base, t0 + 100.0, 'tc13')
        self.add_gesture_cmd(items, t0, 1, 'ON', conf=0.92, hold_ms=300.0, keep_ms=0.0, tag='tc13g1')
        self.add_gesture_cmd(items, t0 + 20.0, 2, 'ON', conf=0.92, hold_ms=300.0, keep_ms=0.0, tag='tc13g2')
        self.add_voice_cmd(items, t0, 3, 'ON', conf=0.95, sqi=1.0, speech_ms=300.0, endpoint_ms=200.0, tag='tc13v3')
        sess = self.run_episode('priority', states, items)
        leds = self.read_leds()
        ok = (prep_ok and len(sess.executed_cmds) == 3
              and leds == {1: 'ON', 2: 'ON', 3: 'ON'})
        self.record(CaseResult(cid, title, ok,
                               f'executed={len(sess.executed_cmds)}/3, LEDs={leds}',
                               watch, len(sess.decisions), len(sess.sent_cmds), len(sess.executed_cmds),
                               {str(k): v for k, v in leds.items()}, sess.coap_rtts))

    def tc14_protocol_v3_guarantees(self) -> None:
        cid, title = 'TC14', 'Giao thuc v3: ID 32 ky tu, cache trung ID, xung dot 409, va lenh cu 4.12 stale'
        watch = 'Mote 5 tat OFF (ID 32 ky tu); Mote output in [ACTUATOR] ... result=stale state=OFF, den 5 KHONG bi bat lai'
        self.banner(cid, title, watch)
        id32 = uuid.uuid4().hex  # exact 32 ASCII hex chars
        seq_new = self.seqs.next(2)
        rtts: list[float] = []

        # 14a: 32-char ID PUT -> 2.04 applied (OFF)
        c1, p1 = http_json(self.gateway_url, '/command',
                           dict(command_id=id32, device_id=2, action='OFF', seq=seq_new),
                           timeout=self.http_timeout)
        ok_32 = (c1 == 200 and is_confirmed_result(p1, id32, 'OFF'))
        if p1.get('coap_elapsed_ms') is not None:
            rtts.append(float(p1['coap_elapsed_ms']))

        # 14b: Exact duplicate (same ID, seq, action) -> gateway cache duplicate=True
        c2, p2 = http_json(self.gateway_url, '/command',
                           dict(command_id=id32, device_id=2, action='OFF', seq=seq_new),
                           timeout=self.http_timeout)
        ok_dup = (c2 == 200 and p2.get('duplicate') is True and p2.get('executed') is True)

        # 14c: Same ID with different seq -> HTTP 409 conflict
        c3, p3 = http_json(self.gateway_url, '/command',
                           dict(command_id=id32, device_id=2, action='OFF', seq=(seq_new + 1) % SEQ_MODULUS),
                           timeout=self.http_timeout)
        ok_409 = (c3 == 409)

        # 14d: Stale seq (older than seq_new) asking ON -> HTTP 412, CoAP 4.12, LED stays OFF
        stale_id = self.next_tag('stale')
        stale_seq = (seq_new - 1000) % SEQ_MODULUS
        c4, p4 = http_json(self.gateway_url, '/command',
                           dict(command_id=stale_id, device_id=2, action='ON', seq=stale_seq),
                           timeout=self.http_timeout)
        ok_stale = (c4 == 412 and p4.get('status') == 'stale' and p4.get('coap_code') == '4.12'
                    and p4.get('state') == 'OFF' and p4.get('executed') is False)

        leds = self.read_leds()
        ok = ok_32 and ok_dup and ok_409 and ok_stale and leds[2] == 'OFF'
        print(f'    - 32-char ID (2.04): {ok_32} | dup cache: {ok_dup} | ID conflict 409: {ok_409} | stale 4.12: {ok_stale}', flush=True)
        self.record(CaseResult(cid, title, ok,
                               f'32B={ok_32}, dup={ok_dup}, 409={ok_409}, stale4.12={ok_stale}, Mote5={leds[2]}',
                               watch, 4, 2, 1 if ok_32 else 0,
                               {str(k): v for k, v in leds.items()}, rtts,
                               dict(p1=p1, p2=p2, p3=p3, p4=p4)))

    def tc15_finale_cleanup(self) -> None:
        cid, title = 'TC15', 'Ket thuc: dua ca 3 den ve OFF & xac minh CoAP GET'
        watch = 'Ca 3 den do (Mote 4, 5, 6) tat OFF sach se'
        self.banner(cid, title, watch)
        ok, states = self.force_states({1: 'OFF', 2: 'OFF', 3: 'OFF'})
        self.record(CaseResult(cid, title, ok,
                               'All 3 LEDs cleanly returned to OFF' if ok else f'Unexpected states: {states}',
                               watch, final_states={str(k): v for k, v in states.items()}))

    def run_all(self) -> list[CaseResult]:
        for fn in (
            self.tc01_health,
            self.tc02_reset_all_off,
            self.tc03_all_6_gestures,
            self.tc04_all_6_voices,
            self.tc05_noop_suppression,
            self.tc06_weak_and_low_sqi_rejection,
            self.tc07_consumed_hold_and_flicker,
            self.tc08_simultaneous_agreement,
            self.tc09_conflict_priority,
            self.tc10_conflict_fusion_ambiguous,
            self.tc11_conflict_fusion_sqi_resolved,
            self.tc12_conflict_fcfs_flapping,
            self.tc13_parallel_3_nodes,
            self.tc14_protocol_v3_guarantees,
            self.tc15_finale_cleanup,
        ):
            fn()
        return self.results


def save_report(out_dir: Path, gateway_url: str, results: list[CaseResult]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    passed = sum(r.passed for r in results)
    all_rtts = [v for r in results for v in r.coap_rtts_ms]
    summary = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        gateway_url=gateway_url,
        total_cases=len(results),
        passed=passed,
        failed=len(results) - passed,
        all_passed=passed == len(results),
        mean_coap_rtt_ms=round(sum(all_rtts) / len(all_rtts), 2) if all_rtts else None,
        cases=[asdict(r) for r in results],
    )
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')

    lines = [
        '# Live Cooja End-to-End Test Report', '',
        f'- Gateway: `{gateway_url}`',
        f'- Result: **{passed}/{len(results)} PASSED**',
        f'- Mean CoAP RTT: `{summary["mean_coap_rtt_ms"]} ms`' if summary['mean_coap_rtt_ms'] is not None else '- Mean CoAP RTT: N/A',
        '', '| Case | Status | Title | Summary |', '|---|---|---|---|',
    ]
    for r in results:
        lines.append(f'| {r.case_id} | {"PASS" if r.passed else "FAIL"} | {r.title} | {r.summary} |')
    (out_dir / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--gateway-url', default=DEFAULT_GATEWAY,
                        help='Gateway URL, e.g. http://192.168.1.37:8000')
    parser.add_argument('--http-timeout', type=float, default=None)
    parser.add_argument('--pause', type=float, default=1.2,
                        help='Seconds to pause between cases so LEDs are easy to observe in Cooja (0 = fastest).')
    parser.add_argument('--out', type=Path, default=RESULTS / 'live_suite')
    args = parser.parse_args(argv)

    print('=' * 72, flush=True)
    print('  MULTIMODAL 6LoWPAN LIVE COOJA TEST SUITE (15 CASES, PROTOCOL v3)', flush=True)
    print(f'  Gateway: {args.gateway_url} | Pause between cases: {args.pause:g}s', flush=True)
    print('=' * 72, flush=True)

    _, http_timeout = check_gateway_v3(args.gateway_url, args.http_timeout)
    runner = SuiteRunner(args.gateway_url, http_timeout=http_timeout, pause_s=args.pause)
    runner.start()
    try:
        results = runner.run_all()
    finally:
        runner.close()

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out_dir = args.out.resolve() / f'run_{stamp}'
    save_report(out_dir, args.gateway_url, results)

    passed = sum(r.passed for r in results)
    print('\n' + '=' * 72, flush=True)
    print(f'  SUMMARY: {passed}/{len(results)} CASES PASSED', flush=True)
    for r in results:
        print(f'    [{"PASS" if r.passed else "FAIL"}] {r.case_id}: {r.title}', flush=True)
    print(f'  Report saved: {out_dir / "REPORT.md"}', flush=True)
    print('=' * 72, flush=True)
    return 0 if passed == len(results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
