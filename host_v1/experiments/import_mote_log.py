"""Import Cooja mote output logs (protocol v3 [ACTUATOR] and [NETSTAT] lines).

Joins application command_ids without subtracting host and Cooja clocks.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

from common import RESULTS, write_csv

# Cooja "Mote output" > File > Save to file writes "<time>\tID:<mote>\t<message>".
# The time is only taken when "ID:" follows it, so a bare "[ACTUATOR] ..." line
# (copied text, other tools) keeps its whole message.
PREFIX_RE = re.compile(r'^(?:(?P<time>\S+)\s+ID:(?P<mote>\d+)\s+)?(?P<msg>.*)$')
ACTUATOR_V3_RE = re.compile(
    r'\[ACTUATOR\]\s+seq=(?P<seq>\d+)\s+id=(?P<id>[A-Za-z0-9_-]+)\s+'
    r'result=(?P<result>applied|dup|stale|conflict)'
    r'(?:\s+last=(?P<last>\d+))?'
    r'(?:\s+state=(?P<state>ON|OFF))?'
)
KV_RE = re.compile(r'([A-Za-z0-9_]+)=([^\s,]+)')


def parse_mote_log(text: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    actuator_rows: list[dict[str, Any]] = []
    netstat_rows: list[dict[str, Any]] = []
    for line_no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        pm = PREFIX_RE.match(line)
        sim_time = pm.group('time') if pm and pm.group('mote') is not None else ''
        mote_id = int(pm.group('mote')) if pm and pm.group('mote') is not None else None
        msg = pm.group('msg') if pm else line

        am = ACTUATOR_V3_RE.search(msg)
        if am:
            actuator_rows.append(dict(
                line=line_no,
                sim_time=sim_time,
                mote_id=mote_id,
                seq=int(am.group('seq')),
                command_id=am.group('id'),
                result=am.group('result'),
                last_seq=int(am.group('last')) if am.group('last') else None,
                state=am.group('state') or '',
                original_line=raw,
            ))
            continue

        if '[NETSTAT]' in msg:
            after = msg.split('[NETSTAT]', 1)[1]
            entry: dict[str, Any] = dict(line=line_no, sim_time=sim_time, mote_id=mote_id)
            for k, v in KV_RE.findall(after):
                try:
                    entry[k] = float(v) if '.' in v else int(v)
                except ValueError:
                    entry[k] = v
            netstat_rows.append(entry)
    return actuator_rows, netstat_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--out', type=Path, default=RESULTS / 'cooja' / 'node_events.csv')
    parser.add_argument('--netstat-out', type=Path, default=None)
    args = parser.parse_args()
    text = args.log.read_text(encoding='utf-8-sig', errors='replace')
    actuator_rows, netstat_rows = parse_mote_log(text)
    write_csv(args.out, actuator_rows,
              ['line', 'sim_time', 'mote_id', 'seq', 'command_id', 'result', 'last_seq', 'state', 'original_line'])
    print(f'Imported {len(actuator_rows)} [ACTUATOR] events to {args.out}')
    if netstat_rows:
        target = args.netstat_out or args.out.with_name('netstat.csv')
        write_csv(target, netstat_rows)
        print(f'Imported {len(netstat_rows)} [NETSTAT] rows to {target}')


if __name__ == '__main__':
    main()
