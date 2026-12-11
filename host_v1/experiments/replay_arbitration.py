"""Deterministic offline replay across fcfs / fusion / priority (protocol v3).

Checks agreement, balanced conflict, quality-resolved conflict, weak evidence,
multi-node independence and delta_t window boundaries across window sizes and
reversed delivery order. No camera, microphone or network sends.
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Any

EXP_DIR = Path(__file__).resolve().parent
HOST_ROOT = EXP_DIR.parent
for _p in (str(EXP_DIR), str(HOST_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from arbitration import Arbitrator  # noqa: E402
from common import write_csv  # noqa: E402

# (name, [(source, device, action, conf, sqi, delta_ms), ...], oracle_by_policy)
BASE_CASES = [
    ('voice_only',
     [('voice', 2, 'ON', 0.95, 1.0, 0)],
     dict(fcfs=[('ACCEPT', 2, 'ON')], fusion=[('ACCEPT', 2, 'ON')], priority=[('ACCEPT', 2, 'ON')])),
    ('agreement',
     [('gesture', 2, 'ON', 0.90, 1.0, 0), ('voice', 2, 'ON', 0.95, 1.0, 0)],
     dict(fcfs=[('ACCEPT', 2, 'ON'), ('ACCEPT', 2, 'ON')],
          fusion=[('ACCEPT', 2, 'ON')], priority=[('ACCEPT', 2, 'ON')])),
    ('balanced_conflict',
     [('gesture', 2, 'OFF', 0.95, 1.0, 0), ('voice', 2, 'ON', 0.95, 1.0, 0)],
     dict(fcfs=[('ACCEPT', 2, 'OFF'), ('ACCEPT', 2, 'ON')],
          fusion=[('AMBIGUOUS', 2, None)], priority=[('ACCEPT', 2, 'OFF')])),
    ('quality_resolves_conflict',
     [('gesture', 2, 'OFF', 0.95, 0.1, 0), ('voice', 2, 'ON', 0.95, 1.0, 0)],
     dict(fcfs=[('ACCEPT', 2, 'OFF'), ('ACCEPT', 2, 'ON')],
          fusion=[('ACCEPT', 2, 'ON')], priority=[('ACCEPT', 2, 'ON')])),
    ('weak_single',
     [('voice', 2, 'ON', 0.55, 1.0, 0)],
     dict(fcfs=[('ACCEPT', 2, 'ON')], fusion=[('REJECT', 2, None)], priority=[('REJECT', 2, None)])),
    ('independent_nodes',
     [('gesture', 1, 'OFF', 0.95, 1.0, 0), ('voice', 3, 'ON', 0.95, 1.0, 0)],
     dict(fcfs=[('ACCEPT', 1, 'OFF'), ('ACCEPT', 3, 'ON')],
          fusion=[('ACCEPT', 1, 'OFF'), ('ACCEPT', 3, 'ON')],
          priority=[('ACCEPT', 1, 'OFF'), ('ACCEPT', 3, 'ON')])),
]


def run_case(entries: list[tuple], policy: str, window_ms: float = 300.0,
             reversed_delivery: bool = False) -> tuple[list[dict], list[dict]]:
    lat = {'voice': 0.0, 'gesture': 0.0} if reversed_delivery else {'voice': 700.0, 'gesture': 300.0}
    lateness = {'voice': 1200.0, 'gesture': 600.0}
    base = 10000.0
    schedule = []
    for i, (source, device, action, conf, sqi, delta) in enumerate(entries):
        field = 'confirmed_monotonic_ms' if source == 'gesture' else 'recognized_monotonic_ms'
        stamp = base + delta + lat[source]
        ev = dict(source=source, device_id=device, action=action, confidence=conf, sqi=sqi,
                  command_id=f'input-{i}', **{field: stamp})
        received = stamp + 10.0 + (200.0 if reversed_delivery and i == 0 else 0.0)
        schedule.append((received, ev))

    arb = Arbitrator(
        window_ms=window_ms,
        latency_ms=lat,
        lateness_ms=lateness,
        accept_threshold=0.75,
        conflict_margin_logodds=0.60,
        policy=policy,
        priority_source='gesture',
        id_generator=lambda: uuid.uuid4().hex,
    )
    outputs, inputs = [], []
    for received, ev in sorted(schedule, key=lambda x: (x[0], x[1]['command_id'])):
        while arb.next_deadline_ms is not None and arb.next_deadline_ms <= received:
            outputs.extend(arb.flush(arb.next_deadline_ms))
        rows, status = arb.submit(ev, received)
        outputs.extend(rows)
        inputs.append(dict(source=ev['source'], status=status, received_ms=received))
    while arb.next_deadline_ms is not None:
        outputs.extend(arb.flush(arb.next_deadline_ms))
    return outputs, inputs


def run_suite() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows, full = [], []
    cases = list(BASE_CASES)
    for delta in (0, 100, 300, 500):
        cases.append((
            f'time_gap_{delta}',
            [('voice', 2, 'ON', 0.95, 1.0, 0), ('gesture', 2, 'OFF', 0.95, 1.0, delta)],
            {},
        ))

    for policy in ('fcfs', 'fusion', 'priority'):
        for window_ms in (100.0, 300.0, 500.0):
            for name, entries, oracles in cases:
                for delayed in (False, True):
                    outputs, inputs = run_case(entries, policy, window_ms, delayed)
                    actual = sorted((o['outcome'], o['device_id'], o['action']) for o in outputs)
                    if name.startswith('time_gap_'):
                        delta = entries[1][-1]
                        if policy == 'fcfs' or delta >= window_ms:
                            oracle = [('ACCEPT', 2, 'OFF'), ('ACCEPT', 2, 'ON')]
                        elif policy == 'priority':
                            oracle = [('ACCEPT', 2, 'OFF')]
                        else:
                            oracle = [('AMBIGUOUS', 2, None)]
                    else:
                        oracle = oracles[policy]
                    passed = actual == sorted(oracle)
                    rows.append(dict(
                        policy=policy, case=name, window_ms=window_ms,
                        reversed_delivery_zero_latency=delayed, passed=passed,
                        expected=json.dumps(sorted(oracle)), actual=json.dumps(actual),
                        rejected_inputs=json.dumps([x for x in inputs if x['status'] not in ('buffered', 'decided')]),
                        actuated_commands=sum(o['outcome'] == 'ACCEPT' and o['actuate'] for o in outputs),
                        max_wait_ms=round(max((o['arbitration_wait_ms'] for o in outputs), default=0.0), 3),
                    ))
                    full.append(dict(policy=policy, case=name, window_ms=window_ms,
                                     reversed_delivery=delayed, inputs=inputs, decisions=outputs))
    return rows, full


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HOST_ROOT.parent / 'results' / 'replay')
    args = parser.parse_args()
    rows, full = run_suite()
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / 'cases.csv', rows)
    (args.out / 'decisions.json').write_text(json.dumps(full, indent=2) + '\n', encoding='utf-8')
    failures = [r for r in rows if not r['passed']]
    print(f'Cases: {len(rows)} | passed: {len(rows) - len(failures)} | mismatches: {len(failures)}')
    print('Results:', args.out)
    if failures:
        for f in failures[:5]:
            print('MISMATCH:', f)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
