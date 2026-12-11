"""Three-device 6LoWPAN network baseline/congestion probe (protocol v3, no recognizers).

Supports sequential and parallel 3-node dispatch, uses monotonic RFC 1982 seq
numbers, never locks out a device after a timeout, and logs full v3 outcomes,
CoAP retransmissions, RTT percentiles and throughput/goodput.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EXP_DIR = Path(__file__).resolve().parent
HOST_ROOT = EXP_DIR.parent
for _p in (str(EXP_DIR), str(HOST_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from command_seq import SequenceAllocator  # noqa: E402
from common import (  # noqa: E402
    check_gateway_v3, http_json, is_confirmed_result, now_ms, percentiles, write_csv,
)


def _classify(http_code: int | None, payload: dict[str, Any], cid: str, action: str, error: str) -> str:
    if error:
        return 'http_error'
    if http_code == 200 and is_confirmed_result(payload, cid, action):
        return 'executed'
    if http_code == 412 and payload.get('status') == 'stale':
        return 'stale'
    if payload.get('status') == 'unknown' or http_code == 504:
        return 'unknown'
    if payload.get('status') == 'rejected' or http_code in (400, 404, 409, 422):
        return 'rejected'
    return 'unconfirmed'


def send_one(gateway_url: str, device: int, action: str, seq: int, cycle: int,
             http_timeout: float) -> dict[str, Any]:
    cid = uuid.uuid4().hex
    cmd = dict(command_id=cid, device_id=device, action=action, seq=seq)
    payload_bytes = len(f'{seq},{cid},{action}'.encode('ascii'))
    started = now_ms()
    code, result, error = None, {}, ''
    try:
        code, result = http_json(gateway_url, '/command', cmd, timeout=http_timeout)
    except Exception as exc:
        error = str(exc)
    ended = now_ms()
    outcome = _classify(code, result, cid, action, error)
    return dict(
        command_id=cid, device_id=device, action=action, seq=seq, cycle=cycle,
        payload_bytes=payload_bytes,
        started_ms=round(started, 3), completed_ms=round(ended, 3),
        http_code=code, outcome=outcome, executed=outcome == 'executed',
        http_rtt_ms=round(ended - started, 3),
        coap_rtt_ms=result.get('coap_elapsed_ms'),
        node_lock_wait_ms=result.get('node_lock_wait_ms'),
        retransmissions=result.get('retransmissions'),
        coap_code=result.get('coap_code'),
        error=error or result.get('error', ''),
        response=result,
    )


def run_probe(gateway_url: str, cycles: int, interval: float, mode: str,
              http_timeout: float, devices: tuple[int, ...] = (1, 2, 3),
              on_record=None) -> tuple[list[dict[str, Any]], float]:
    allocator = SequenceAllocator()
    records: list[dict[str, Any]] = []
    t_start = time.monotonic()
    try:
        for cycle in range(cycles):
            for action in ('ON', 'OFF'):
                if mode == 'parallel':
                    batch: dict[int, dict[str, Any]] = {}

                    def _worker(dev: int, seq_val: int) -> None:
                        batch[dev] = send_one(gateway_url, dev, action, seq_val, cycle, http_timeout)

                    threads = [threading.Thread(target=_worker, args=(d, allocator.next(d)))
                               for d in devices]
                    for th in threads:
                        th.start()
                    for th in threads:
                        th.join()
                    for d in devices:
                        row = batch[d]
                        records.append(row)
                        if on_record:
                            on_record(row)
                    if interval > 0:
                        time.sleep(interval)
                else:
                    for d in devices:
                        row = send_one(gateway_url, d, action, allocator.next(d), cycle, http_timeout)
                        records.append(row)
                        if on_record:
                            on_record(row)
                        if interval > 0:
                            time.sleep(interval)
    except KeyboardInterrupt:
        print('Probe stopped early; partial results retained.', flush=True)
    return records, max(1e-6, time.monotonic() - t_start)


def summarize(records: list[dict[str, Any]], elapsed_s: float) -> dict[str, Any]:
    counts = Counter(r['outcome'] for r in records)
    confirmed = [r for r in records if r['executed']]
    retx = [int(r['retransmissions']) for r in records if r['retransmissions'] is not None]
    coap_rtts = [float(r['coap_rtt_ms']) for r in confirmed if r['coap_rtt_ms'] is not None]
    confirmed_bytes = sum(int(r['payload_bytes']) for r in confirmed)
    return dict(
        sent=len(records),
        confirmed=len(confirmed),
        delivery_rate=round(len(confirmed) / len(records), 4) if records else None,
        outcomes=dict(counts),
        stale=counts['stale'],
        unknown=counts['unknown'],
        rejected=counts['rejected'],
        http_error=counts['http_error'],
        total_retransmissions=sum(retx),
        mean_retransmissions=round(sum(retx) / len(retx), 4) if retx else None,
        retransmitted_commands=sum(1 for x in retx if x > 0),
        elapsed_s=round(elapsed_s, 3),
        offered_cmd_per_s=round(len(records) / elapsed_s, 4),
        goodput_cmd_per_s=round(len(confirmed) / elapsed_s, 4),
        goodput_payload_Bps=round(confirmed_bytes / elapsed_s, 3),
        http_rtt=percentiles([r['http_rtt_ms'] for r in confirmed]),
        coap_rtt=percentiles(coap_rtts),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gateway-url', default='http://192.168.81.128:8000')
    parser.add_argument('--http-timeout', type=float, default=None,
                        help='HTTP timeout in seconds (default: max(15, gateway coap_timeout + 3)).')
    parser.add_argument('--cycles', type=int, default=10, help='ON+OFF cycles across all 3 devices.')
    parser.add_argument('--interval', type=float, default=0.5, help='Pause in seconds between sends/batches.')
    parser.add_argument('--mode', choices=('sequential', 'parallel'), default='sequential')
    parser.add_argument('--condition', required=True, help='Condition label, e.g. light_nullrdc, cong5_contikimac8.')
    parser.add_argument('--simulation-seed', required=True, help='Cooja randomseed for this run.')
    parser.add_argument('--mac', default='nullmac')
    parser.add_argument('--rdc', default='nullrdc')
    parser.add_argument('--check-rate', type=int, default=8)
    parser.add_argument('--topology', default='1hop')
    parser.add_argument('--load-nodes', type=int, default=0)
    parser.add_argument('--load-pps', type=float, default=0.0)
    parser.add_argument('--out', type=Path, default=HOST_ROOT.parent / 'results' / 'network')
    args = parser.parse_args()

    if not 1 <= args.cycles <= 10000 or args.interval < 0:
        parser.error('Invalid --cycles or --interval')
    health, http_timeout = check_gateway_v3(args.gateway_url, args.http_timeout)

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out = args.out.resolve() / f'{args.condition}_seed{args.simulation_seed}_{stamp}'
    out.mkdir(parents=True)
    meta = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    meta['resolved_http_timeout'] = http_timeout
    (out / 'condition.json').write_text(json.dumps(dict(
        arguments=meta, health=health,
        note='Network load parameters are declared metadata; verify actual load with Cooja logs.',
    ), indent=2) + '\n', encoding='utf-8')

    with (out / 'requests.jsonl').open('w', encoding='utf-8') as f:
        def _log(row: dict[str, Any]) -> None:
            f.write(json.dumps(row) + '\n')
            f.flush()
            print(f"dev={row['device_id']} {row['action']} seq={row['seq']} -> {row['outcome']} "
                  f"http={row['http_rtt_ms']:.1f}ms coap={row['coap_rtt_ms']}ms "
                  f"retx={row['retransmissions']}", flush=True)

        records, elapsed_s = run_probe(args.gateway_url, args.cycles, args.interval,
                                       args.mode, http_timeout, on_record=_log)

    flat = [{k: v for k, v in r.items() if k != 'response'} for r in records]
    write_csv(out / 'requests.csv', flat)
    summary = summarize(records, elapsed_s)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print('Summary:', json.dumps(summary))
    print('Saved:', out)


if __name__ == '__main__':
    main()
