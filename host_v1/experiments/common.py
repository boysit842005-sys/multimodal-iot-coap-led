"""Shared helpers for protocol-v3 experiments. Standard library only."""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

EXP_DIR = Path(__file__).resolve().parent
HOST_ROOT = EXP_DIR.parent
RESULTS = HOST_ROOT.parent / 'results'
DEFAULT_GATEWAY = 'http://192.168.81.128:8000'
if str(HOST_ROOT) not in sys.path:
    sys.path.insert(0, str(HOST_ROOT))

PROTOCOL_VERSION = 3
LABELS = ('C1', 'C2', 'C3', 'C4', 'C5', 'C6')
COMMANDS = {
    code: dict(
        device_id=i // 2 + 1,
        action='ON' if i % 2 == 0 else 'OFF',
        voice='light ' + ('one', 'two', 'three')[i // 2] + (' on' if i % 2 == 0 else ' off'),
        gesture=('Thumb_Up', 'Thumb_Down', 'Victory', 'Closed_Fist', 'Pointing_Up', 'Open_Palm')[i],
    )
    for i, code in enumerate(LABELS)
}


def now_ms() -> float:
    return time.monotonic_ns() / 1e6


def label(device: Any, action: Any) -> str:
    if type(device) is int and device in (1, 2, 3) and action in ('ON', 'OFF'):
        return LABELS[(device - 1) * 2 + (action == 'OFF')]
    return 'NONE'


def write_csv(path: str | Path, rows: Iterable[dict[str, Any]],
              fields: Sequence[str] | None = None) -> None:
    rows = list(rows)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    header = list(fields) if fields is not None else sorted({k for r in rows for k in r})
    with target.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=header, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    target = Path(path)
    with target.open(encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except ValueError as exc:
                    raise ValueError(f'Malformed JSONL line {line_no} in {target}') from exc
    return rows


def http_json(url: str, path: str, body: dict[str, Any] | None = None,
              timeout: float = 18.0) -> tuple[int, dict[str, Any]]:
    data = None if body is None else json.dumps(body).encode('utf-8')
    headers = {'Content-Type': 'application/json'} if data is not None else {}
    request = Request(url.rstrip('/') + path, data=data, headers=headers,
                      method='POST' if data is not None else 'GET')
    try:
        response = build_opener(ProxyHandler({})).open(request, timeout=timeout)
    except HTTPError as exc:
        response = exc
    with response:
        raw = response.read(65537)
        if len(raw) > 65536:
            raise ValueError('Response too large')
        return response.code, json.loads(raw.decode('utf-8'))


def check_gateway_v3(url: str, http_timeout: float | None = None) -> tuple[dict[str, Any], float]:
    """Verify gateway /health reports protocol v3 and pick a safe HTTP timeout."""
    code, health = http_json(url, '/health', timeout=5.0)
    if code != 200 or health.get('mode') != 'coap' or not health.get('command_id_echo'):
        raise RuntimeError('Gateway /health check failed or missing CoAP mode')
    if health.get('protocol') != PROTOCOL_VERSION:
        raise RuntimeError(f'Gateway reports protocol {health.get("protocol")}, need {PROTOCOL_VERSION}')
    coap_timeout = float(health.get('coap_timeout_s', 10.0))
    min_http = coap_timeout + 2.0
    if http_timeout is None:
        resolved = max(15.0, coap_timeout + 3.0)
    else:
        if http_timeout < min_http:
            raise ValueError(f'--http-timeout ({http_timeout:g} s) must be >= {min_http:g} s '
                             f'(gateway coap_timeout {coap_timeout:g} s + 2 s)')
        resolved = float(http_timeout)
    return health, resolved


def is_confirmed_result(payload: dict[str, Any] | None, command_id: str, action: str) -> bool:
    """True only when the node echoed command_id, state and CoAP 2.04."""
    if not isinstance(payload, dict):
        return False
    return (payload.get('executed') is True
            and payload.get('command_id_verified') is True
            and payload.get('node_command_id') == command_id
            and payload.get('state') == action
            and payload.get('coap_code') == '2.04')


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def sample_stats(values: Iterable[float]) -> dict[str, Any]:
    """Mean and sample standard deviation (ddof=1 for n >= 2, 0 for n == 1)."""
    xs = [float(v) for v in values if v is not None and math.isfinite(v)]
    n = len(xs)
    if n == 0:
        return dict(n=0, mean=None, std=None, min=None, max=None)
    mean = sum(xs) / n
    var = sum((x - mean) ** 2 for x in xs) / (n - 1) if n >= 2 else 0.0
    return dict(n=n, mean=round(mean, 4), std=round(math.sqrt(var), 4),
                min=round(min(xs), 4), max=round(max(xs), 4))


def host_args(argv: Sequence[str] | None = None):
    """Parse main.py CLI options with the exact same defaults as main.py."""
    import main as host_main
    return host_main.build_parser().parse_args(list(argv or ()))


def median(values: Iterable[float]) -> float | None:
    xs = sorted(float(v) for v in values if v is not None and math.isfinite(v))
    return round(_quantile(xs, 0.5), 3) if xs else None


def percentiles(values: Iterable[float]) -> dict[str, Any]:
    xs = sorted(float(v) for v in values if v is not None and math.isfinite(v))
    n = len(xs)
    if n == 0:
        return dict(n=0, mean_ms=None, std_ms=None, median_ms=None, p95_ms=None)
    mean = sum(xs) / n
    var = sum((x - mean) ** 2 for x in xs) / (n - 1) if n >= 2 else 0.0
    return dict(n=n, mean_ms=round(mean, 3), std_ms=round(math.sqrt(var), 3),
                median_ms=round(_quantile(xs, 0.5), 3), p95_ms=round(_quantile(xs, 0.95), 3))
