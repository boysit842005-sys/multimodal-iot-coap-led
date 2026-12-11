"""Evaluate near-simultaneous voice + gesture commands across delta_t (ms).

Runs real Arbitrator (fcfs | fusion | priority) either locally (--local-only,
virtual clock) or live through GatewaySender -> gateway.py -> Cooja 6LoWPAN
under light or congested network conditions.

Scenarios tested at every delta_t:
  - conflict_same_node:    gesture OFF vs voice ON on device 1
  - agreement_same_node:   gesture ON  +  voice ON on device 2
  - independent_diff_nodes: gesture OFF on device 1 + voice ON on device 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EXP_DIR = Path(__file__).resolve().parent
HOST_ROOT = EXP_DIR.parent
for _p in (str(EXP_DIR), str(HOST_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from arbitration import Arbitrator  # noqa: E402
from command_seq import SequenceAllocator  # noqa: E402
from common import (  # noqa: E402
    check_gateway_v3, is_confirmed_result, now_ms, percentiles, write_csv,
)
from main import GatewaySender  # noqa: E402

SCENARIOS = (
    ('conflict_same_node',     (1, 'OFF', 0.92), (1, 'ON', 0.95)),
    ('agreement_same_node',    (2, 'ON',  0.92), (2, 'ON', 0.95)),
    ('independent_diff_nodes', (1, 'OFF', 0.92), (2, 'ON', 0.95)),
)


def _make_arbitrator(policy: str, priority_source: str, window_ms: float,
                     accept_threshold: float, priority_fallback: bool) -> Arbitrator:
    return Arbitrator(
        window_ms=window_ms,
        latency_ms={'voice': 700, 'gesture': 300},
        lateness_ms={'voice': 4000, 'gesture': 450},
        accept_threshold=accept_threshold,
        reject_threshold=0.60,
        refractory_ms=500,
        policy=policy,
        priority_source=priority_source,
        priority_fallback=priority_fallback,
        id_generator=lambda: uuid.uuid4().hex,
    )


def build_schedule(t0: float, scenario: str, g_spec: tuple[int, str, float],
                   v_spec: tuple[int, str, float], delta_ms: float,
                   speech_ms: float, endpoint_ms: float,
                   trial_tag: str) -> list[tuple[float, int, str, dict[str, Any]]]:
    """Build realistic voice_state + gesture + voice events starting at t0 / t0+delta_ms."""
    g_dev, g_act, g_conf = g_spec
    v_dev, v_act, v_conf = v_spec
    v_start = t0 + delta_ms
    v_final = v_start + speech_ms + endpoint_ms
    items: list[tuple[float, int, str, dict[str, Any]]] = []

    # Voice idle heartbeat before speech starts so arbiter knows voice_state is live.
    t_idle = t0 - 200.0
    items.append((t_idle, 0, 'voice_state', dict(
        event_kind='voice_state', source='voice', command_id=f'vs-pre-{trial_tag}',
        speaking=False, observed_monotonic_ms=t_idle,
    )))

    # Speaking heartbeats while utterance is in progress (every 250 ms).
    t = v_start + 100.0
    idx = 0
    while t < v_final:
        idx += 1
        items.append((t, 1, 'voice_state', dict(
            event_kind='voice_state', source='voice', command_id=f'vs-sp-{trial_tag}-{idx}',
            speaking=True, observed_monotonic_ms=t, utterance_start_monotonic_ms=v_start,
        )))
        t += 250.0

    # Gesture confirmed after 300 ms hold.
    g_stamp = t0 + 300.0
    items.append((g_stamp + 10.0, 2, 'command', dict(
        command_id=f'g-{trial_tag}', source='gesture', device_id=g_dev, action=g_act,
        confidence=g_conf, confirmed_monotonic_ms=g_stamp,
        capture_monotonic_ms=g_stamp, stable_hold_ms=300.0,
    )))

    # Voice FINAL followed immediately by idle voice_state.
    items.append((v_final + 10.0, 2, 'command', dict(
        command_id=f'v-{trial_tag}', source='voice', device_id=v_dev, action=v_act,
        confidence=v_conf, sqi=1.0, recognized_monotonic_ms=v_final,
        utterance_start_monotonic_ms=v_start,
    )))
    items.append((v_final + 11.0, 3, 'voice_state', dict(
        event_kind='voice_state', source='voice', command_id=f'vs-end-{trial_tag}',
        speaking=False, observed_monotonic_ms=v_final + 11.0,
    )))
    return sorted(items, key=lambda x: (x[0], x[1]))


def expected_actions(scenario: str, policy: str, priority_source: str,
                     delta_ms: float, window_ms: float) -> list[tuple[int, str]]:
    """Canonical expected (device_id, action) list for a scenario and policy."""
    if scenario == 'independent_diff_nodes':
        return [(1, 'OFF'), (2, 'ON')]
    if scenario == 'agreement_same_node':
        if policy == 'fcfs':
            return [(2, 'ON'), (2, 'ON')]
        return [(2, 'ON')] if delta_ms < window_ms else [(2, 'ON'), (2, 'ON')]
    # conflict_same_node: gesture OFF vs voice ON on device 1
    if policy == 'fcfs':
        return [(1, 'OFF'), (1, 'ON')]
    if delta_ms >= window_ms:
        return [(1, 'OFF'), (1, 'ON')]
    if policy == 'priority':
        return [(1, 'OFF' if priority_source == 'gesture' else 'ON')]
    return []  # fusion: balanced 0.92 vs 0.95 -> AMBIGUOUS (no actuation)


def _sleep_until(target_ms: float) -> None:
    while True:
        rem = (target_ms - now_ms()) / 1000.0
        if rem <= 0:
            return
        time.sleep(min(0.02, rem))


def run_trial(scenario: str, g_spec: tuple[int, str, float], v_spec: tuple[int, str, float],
              delta_ms: float, repeat: int, policy: str, priority_source: str,
              window_ms: float, accept_threshold: float, priority_fallback: bool,
              speech_ms: float, endpoint_ms: float, sender: GatewaySender | None,
              wait_timeout: float) -> dict[str, Any]:
    live = sender is not None
    t0 = (now_ms() + 250.0) if live else 10000.0
    tag = f'{scenario[:4]}-d{int(delta_ms)}-r{repeat}-{uuid.uuid4().hex[:6]}'
    arb = _make_arbitrator(policy, priority_source, window_ms, accept_threshold, priority_fallback)
    schedule = build_schedule(t0, scenario, g_spec, v_spec, delta_ms, speech_ms, endpoint_ms, tag)

    decisions: list[dict[str, Any]] = []
    submitted_ids: list[str] = []
    net_results: dict[str, dict[str, Any]] = {}
    superseded = 0

    def _drain_net() -> None:
        if sender is None:
            return
        for res in sender.drain():
            if res['transport_status'] == 'sent':
                continue
            status = res['transport_status']
            applied = arb.acknowledge(res['device_id'], res['command_id'], success=status == 'executed')
            state = (res.get('response') or {}).get('state')
            if status == 'stale' and applied and state in ('ON', 'OFF'):
                arb.set_device_state(res['device_id'], state)
            net_results[res['command_id']] = res

    def _consume(rows: list[dict[str, Any]]) -> None:
        nonlocal superseded
        for row in rows:
            decisions.append(row)
            if row['outcome'] == 'ACCEPT' and row['actuate'] and sender is not None:
                status, prev = sender.submit(row)
                if status == 'queued':
                    submitted_ids.append(row['output_id'])
                if prev is not None:
                    superseded += 1
                    old = prev['command']
                    arb.acknowledge(old['device_id'], old['command_id'], success=False)

    for scheduled_t, _, kind, ev in schedule:
        if live:
            while arb.next_deadline_ms is not None and arb.next_deadline_ms <= scheduled_t:
                _sleep_until(arb.next_deadline_ms)
                _drain_net()
                _consume(arb.flush(now_ms()))
            _sleep_until(scheduled_t)
            _drain_net()
            t_now = now_ms()
        else:
            while arb.next_deadline_ms is not None and arb.next_deadline_ms <= scheduled_t:
                _consume(arb.flush(arb.next_deadline_ms))
            t_now = scheduled_t

        if kind == 'voice_state':
            arb.update_voice_state(ev, t_now)
        else:
            rows, _ = arb.submit(ev, t_now)
            _consume(rows)
        _consume(arb.flush(t_now))

    while arb.next_deadline_ms is not None:
        if live:
            _sleep_until(arb.next_deadline_ms)
            _drain_net()
            _consume(arb.flush(now_ms()))
        else:
            _consume(arb.flush(arb.next_deadline_ms))

    # Wait for all live network exchanges belonging to this trial to complete.
    if sender is not None:
        pending = set(submitted_ids)
        deadline = time.monotonic() + wait_timeout * max(1, len(pending)) + 2.0
        while pending - set(net_results) and time.monotonic() < deadline:
            _drain_net()
            time.sleep(0.02)
        _drain_net()

    accepted = [(d['device_id'], d['action']) for d in decisions if d['outcome'] == 'ACCEPT']
    actuated = [(d['device_id'], d['action']) for d in decisions if d['outcome'] == 'ACCEPT' and d['actuate']]
    expected = expected_actions(scenario, policy, priority_source, delta_ms, window_ms)

    # Flapping = opposite actions accepted on the SAME device within one near-simultaneous trial.
    by_dev: dict[int, set[str]] = defaultdict(set)
    for dev, act in accepted:
        by_dev[dev].add(act)
    flapping = any(len(acts) > 1 for acts in by_dev.values())

    confirmed = [net_results[cid] for cid in submitted_ids
                 if cid in net_results
                 and net_results[cid].get('transport_status') == 'executed'
                 and is_confirmed_result(net_results[cid].get('response'),
                                         cid, net_results[cid].get('action', ''))]
    stale = sum(1 for cid in submitted_ids if net_results.get(cid, {}).get('transport_status') == 'stale')
    unknown = sum(1 for cid in submitted_ids if net_results.get(cid, {}).get('transport_status') == 'unknown')
    retx = [int((net_results[cid].get('response') or {}).get('retransmissions', 0))
            for cid in submitted_ids if cid in net_results and (net_results[cid].get('response') or {}).get('retransmissions') is not None]
    coap_rtts = [float(r['response']['coap_elapsed_ms']) for r in confirmed
                 if (r.get('response') or {}).get('coap_elapsed_ms') is not None]
    waits = [float(d['arbitration_wait_ms']) for d in decisions]
    e2e = [float(r['completed_ms']) - t0 for r in confirmed]

    return dict(
        trial_tag=tag, scenario=scenario, policy=policy, priority_source=priority_source,
        delta_ms=delta_ms, repeat=repeat, live=live,
        expected_actions=expected, accepted_actions=accepted, actuated_actions=actuated,
        outcomes=[d['outcome'] for d in decisions],
        reasons=[d['reason'] for d in decisions],
        resolution_match=sorted(accepted) == sorted(expected),
        decisions_count=len(decisions),
        accepted_count=len(accepted),
        actuated_count=len(actuated),
        commands_sent=len(submitted_ids) if live else len(actuated),
        commands_confirmed=len(confirmed) if live else len(actuated),
        flapping=flapping,
        redundant_commands=max(0, (len(submitted_ids) if live else len(actuated)) - 1) if scenario == 'agreement_same_node' else 0,
        superseded=superseded,
        stale=stale,
        unknown=unknown,
        coap_retransmissions=sum(retx),
        max_arbitration_wait_ms=round(max(waits), 3) if waits else 0.0,
        mean_coap_rtt_ms=round(sum(coap_rtts) / len(coap_rtts), 3) if coap_rtts else None,
        max_e2e_from_start_ms=round(max(e2e), 3) if e2e else None,
    )


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[(r['scenario'], float(r['delta_ms']))].append(r)
    cells = []
    for (scenario, delta), items in sorted(grouped.items()):
        n = len(items)
        sent = sum(x['commands_sent'] for x in items)
        conf = sum(x['commands_confirmed'] for x in items)
        cells.append(dict(
            scenario=scenario, delta_ms=delta, trials=n,
            resolution_match_rate=round(sum(x['resolution_match'] for x in items) / n, 4),
            flapping_rate=round(sum(x['flapping'] for x in items) / n, 4),
            mean_commands_sent=round(sent / n, 3),
            delivery_rate=round(conf / sent, 4) if sent else None,
            total_stale=sum(x['stale'] for x in items),
            total_unknown=sum(x['unknown'] for x in items),
            total_retransmissions=sum(x['coap_retransmissions'] for x in items),
            arbitration_wait=percentiles([x['max_arbitration_wait_ms'] for x in items]),
            coap_rtt=percentiles([x['mean_coap_rtt_ms'] for x in items if x['mean_coap_rtt_ms'] is not None]),
            e2e_from_start=percentiles([x['max_e2e_from_start_ms'] for x in items if x['max_e2e_from_start_ms'] is not None]),
        ))
    return dict(total_trials=len(rows),
                overall_match_rate=round(sum(r['resolution_match'] for r in rows) / len(rows), 4) if rows else None,
                overall_flapping_rate=round(sum(r['flapping'] for r in rows) / len(rows), 4) if rows else None,
                total_commands_sent=sum(r['commands_sent'] for r in rows),
                total_commands_confirmed=sum(r['commands_confirmed'] for r in rows),
                by_scenario_delta=cells)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', choices=('fcfs', 'fusion', 'priority'), default='priority')
    parser.add_argument('--priority-source', choices=('gesture', 'voice'), default='gesture')
    parser.add_argument('--priority-fallback', action='store_true')
    parser.add_argument('--window-ms', type=float, default=300.0)
    parser.add_argument('--accept-threshold', type=float, default=0.75)
    parser.add_argument('--deltas', type=float, nargs='+', default=[0, 100, 200, 300, 500, 1000])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--speech-ms', type=float, default=500.0)
    parser.add_argument('--endpoint-ms', type=float, default=300.0)
    parser.add_argument('--condition', default='local')
    parser.add_argument('--simulation-seed', default='0')
    parser.add_argument('--gateway-url', default='http://192.168.81.128:8000')
    parser.add_argument('--http-timeout', type=float, default=None)
    parser.add_argument('--local-only', action='store_true', help='Virtual clock, no network sends.')
    parser.add_argument('--out', type=Path, default=HOST_ROOT.parent / 'results' / 'concurrent')
    args = parser.parse_args()

    if args.repeats < 1 or args.window_ms <= 0:
        parser.error('Invalid --repeats or --window-ms')

    sender = None
    health = None
    http_timeout = 15.0
    if not args.local_only:
        health, http_timeout = check_gateway_v3(args.gateway_url, args.http_timeout)
        coalesce = args.policy != 'fcfs'
        max_age = 1500.0 if coalesce else None
        sender = GatewaySender(args.gateway_url, (1, 2, 3), timeout=http_timeout,
                               max_age_ms=max_age, seq_allocator=SequenceAllocator(),
                               coalesce=coalesce)
        sender.start()

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out = args.out.resolve() / f'{args.condition}_{args.policy}_seed{args.simulation_seed}_{stamp}'
    out.mkdir(parents=True)
    meta = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (out / 'condition.json').write_text(json.dumps(dict(arguments=meta, health=health), indent=2) + '\n', encoding='utf-8')

    rows: list[dict[str, Any]] = []
    try:
        with (out / 'trials.jsonl').open('w', encoding='utf-8') as f:
            for repeat in range(1, args.repeats + 1):
                for delta in args.deltas:
                    for scenario, g_spec, v_spec in SCENARIOS:
                        row = run_trial(
                            scenario, g_spec, v_spec, delta, repeat,
                            args.policy, args.priority_source, args.window_ms,
                            args.accept_threshold, args.priority_fallback,
                            args.speech_ms, args.endpoint_ms, sender, http_timeout,
                        )
                        rows.append(row)
                        f.write(json.dumps(row) + '\n')
                        f.flush()
                        print(f"[{args.policy}] {scenario:22s} dt={delta:4.0f}ms r={repeat} -> "
                              f"match={row['resolution_match']} sent={row['commands_sent']} "
                              f"flap={row['flapping']} coap={row['mean_coap_rtt_ms']}ms", flush=True)
    finally:
        if sender is not None:
            sender.close()

    csv_rows = [dict(
        {k: json.dumps(v) if isinstance(v, list) else v for k, v in r.items()}
    ) for r in rows]
    write_csv(out / 'trials.csv', csv_rows)
    summary = summarize(rows)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print('Summary:', json.dumps({k: v for k, v in summary.items() if k != 'by_scenario_delta'}))
    print('Saved:', out)


if __name__ == '__main__':
    main()
