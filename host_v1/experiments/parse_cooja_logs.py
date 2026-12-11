"""Parse Cooja Mote Log, PowerTracker and RadioLogger outputs into WSN metrics.

Covers node [ACTUATOR] results (applied/dup/stale), ETX, RPL rank/parent
switches, MAC queue occupancy & retransmissions (from [NETSTAT] lines, which
the current firmware does NOT print -- see summarize_mote_log), Radio Duty Cycle & estimated CC2420 radio power (from
PowerTracker), and 6LoWPAN fragmentation / Protocol Overhead / Throughput
(from RadioLogger). Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from common import sample_stats, write_csv
from import_mote_log import parse_mote_log

# Telos/Sky CC2420 @ 3.0 V (Polastre et al., IPSN 2005 / Chapter 4 slide 16).
SUPPLY_V = 3.0
I_TX_MA = 19.5
I_RX_MA = 21.8
I_SLEEP_MA = 0.0051

# Percentages are printed with Java's String.format("%2.2f"), which uses the VM's
# locale: "2.50 %" (en_US) or "2,50 %" (vi_VN, de_DE, ...). Both are accepted.
PT_INLINE_RE = re.compile(
    r'^(?P<node>AVG|[A-Za-z][A-Za-z0-9_-]*(?:\s+\d+)?|\d+)\s+'
    r'ON\s+(?P<on>\d+(?:[.,]\d+)?)\s*%\s+'
    r'TX\s+(?P<tx>\d+(?:[.,]\d+)?)\s*%\s+'
    r'RX\s+(?P<rx>\d+(?:[.,]\d+)?)\s*%'
    r'(?:\s+INT(?:F)?\s+(?P<intf>\d+(?:[.,]\d+)?)\s*%)?',
    re.IGNORECASE,
)
PT_LINE_RE = re.compile(
    r'^(?P<node>AVG|[A-Za-z][A-Za-z0-9_-]*(?:\s+\d+)?|\d+)\s+(?P<metric>ON|TX|RX|INT|INTF)\s+'
    r'(?:\d+(?:[.,]\d+)?\s*(?:us|ms|s)\s+)?(?P<pct>\d+(?:[.,]\d+)?)\s*%',
    re.IGNORECASE,
)


def _pct(text: str) -> float:
    return float(text.replace(',', '.'))
# Cooja RadioLogger "Data" column: "<length>: <analyzer text>" (6LoWPAN analyzer,
# e.g. "75: 15.4 D ...|IPHC ...|FRAG1 ...") or "<length>: 0x41881234 ..." (raw view,
# 4-byte hex groups). Hand-made exports may list single hex bytes "41 88 ...".
LEN_PREFIX_RE = re.compile(r'^\s*(\d+)\s*:\s*(.*)$')
FRAG_TEXT_RE = re.compile(r'FRAG(?:1|N)\b', re.IGNORECASE)
HEX_BYTE_RE = re.compile(r'^[0-9a-fA-F]{2}$')
MMSS_RE = re.compile(r'^(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)$')


def _estimate_power_mw(on_pct: float, tx_pct: float) -> float:
    f_on = max(0.0, min(1.0, on_pct / 100.0))
    f_tx = max(0.0, min(f_on, tx_pct / 100.0))
    f_rx_idle = max(0.0, f_on - f_tx)
    f_sleep = max(0.0, 1.0 - f_on)
    return round(SUPPLY_V * (f_tx * I_TX_MA + f_rx_idle * I_RX_MA + f_sleep * I_SLEEP_MA), 4)


def parse_powertracker(text: str) -> dict[str, Any]:
    """Parse either 1-line or multi-line Cooja PowerTracker text output."""
    per_node: dict[str, dict[str, float]] = defaultdict(dict)
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = PT_INLINE_RE.match(line)
        if m:
            node = re.sub(r'\s+', '_', m.group('node').strip())
            per_node[node]['on_pct'] = _pct(m.group('on'))
            per_node[node]['tx_pct'] = _pct(m.group('tx'))
            per_node[node]['rx_pct'] = _pct(m.group('rx'))
            if m.group('intf') is not None:
                per_node[node]['int_pct'] = _pct(m.group('intf'))
            continue
        m2 = PT_LINE_RE.match(line)
        if m2:
            node = re.sub(r'\s+', '_', m2.group('node').strip())
            metric = m2.group('metric').lower()
            key = 'int_pct' if metric.startswith('int') else f'{metric}_pct'
            per_node[node][key] = _pct(m2.group('pct'))

    rows = []
    for node, vals in sorted(per_node.items()):
        if node.upper() == 'AVG' or 'on_pct' not in vals:
            continue
        tx = vals.get('tx_pct', 0.0)
        rx = vals.get('rx_pct', 0.0)
        intf = vals.get('int_pct', 0.0)
        rows.append(dict(
            node=node,
            radio_on_pct=round(vals['on_pct'], 4),
            radio_tx_pct=round(tx, 4),
            radio_rx_pct=round(rx, 4),
            radio_int_pct=round(intf, 4),
            est_radio_power_mw=_estimate_power_mw(vals['on_pct'], tx),
        ))

    if not rows and 'AVG' in per_node and 'on_pct' in per_node['AVG']:
        avg = per_node['AVG']
        rows.append(dict(
            node='AVG',
            radio_on_pct=round(avg['on_pct'], 4),
            radio_tx_pct=round(avg.get('tx_pct', 0.0), 4),
            radio_rx_pct=round(avg.get('rx_pct', 0.0), 4),
            radio_int_pct=round(avg.get('int_pct', 0.0), 4),
            est_radio_power_mw=_estimate_power_mw(avg['on_pct'], avg.get('tx_pct', 0.0)),
        ))

    return dict(
        nodes=rows,
        radio_duty_cycle_pct=sample_stats(r['radio_on_pct'] for r in rows),
        radio_tx_pct=sample_stats(r['radio_tx_pct'] for r in rows),
        radio_rx_pct=sample_stats(r['radio_rx_pct'] for r in rows),
        est_radio_power_mw=sample_stats(r['est_radio_power_mw'] for r in rows),
        power_model=f'Telos/CC2420 @ {SUPPLY_V}V (TX {I_TX_MA}mA, RX/Idle {I_RX_MA}mA, Sleep {I_SLEEP_MA}mA)',
    )


def _parse_time_s(value: str) -> float | None:
    s = value.strip()
    if not s:
        return None
    m = MMSS_RE.match(s)
    if m:
        h = int(m.group(1) or 0)
        return h * 3600.0 + int(m.group(2)) * 60.0 + float(m.group(3))
    try:
        # RadioLogger / LogListener print unformatted times in milliseconds.
        return float(s) / 1e3
    except ValueError:
        return None


def _hex_bytes(text: str) -> list[str]:
    """Frame bytes from '0x41881234 ...', '0x41 0x88 ...' or '41 88 12 ...'."""
    tokens = text.strip().split()
    if not tokens:
        return []
    if tokens[0][:2].lower() == '0x':
        cleaned = [tok[2:] if tok[:2].lower() == '0x' else tok for tok in tokens]
        if not all(c and re.fullmatch(r'[0-9a-fA-F]+', c) for c in cleaned):
            return []
        digits = ''.join(cleaned)
        return [digits[i:i + 2] for i in range(0, len(digits) - 1, 2)]
    return tokens if all(HEX_BYTE_RE.match(x) for x in tokens) else []


def _is_fragment_hex(hex_tokens: list[str]) -> bool:
    """Check 6LoWPAN FRAG1 (11000xxx) / FRAGN (11100xxx) dispatch after 802.15.4 MAC hdr."""
    if len(hex_tokens) < 12:
        return False
    vals = [int(h, 16) for h in hex_tokens]
    fcf_lo, fcf_hi = vals[0], vals[1]
    if (fcf_lo & 0x07) != 1:  # Not a Data frame
        return False
    dst_mode = (fcf_hi >> 2) & 0x03
    src_mode = (fcf_hi >> 6) & 0x03
    if dst_mode == 1 or src_mode == 1:
        return False
    pan_comp = (fcf_lo >> 6) & 0x01
    offset = 3  # 2B FCF + 1B DSN
    if dst_mode:
        offset += 2 + (2 if dst_mode == 2 else 8)
    if src_mode:
        offset += (0 if pan_comp and dst_mode else 2) + (2 if src_mode == 2 else 8)
    if offset >= len(vals):
        return False
    disp = vals[offset]
    return (disp & 0xF8) in (0xC0, 0xE0)


def parse_radiologger(text: str, app_payload_bytes: int | None = None) -> dict[str, Any]:
    """Parse Cooja RadioLogger TSV/CSV export into overhead, fragmentation & throughput."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return dict(total_frames=0)
    delim = '\t' if any('\t' in ln for ln in lines[:5]) else ','
    reader = csv.reader(lines, delimiter=delim,
                        quoting=csv.QUOTE_NONE if delim == '\t' else csv.QUOTE_MINIMAL)
    rows = list(reader)
    if rows and any(tok.strip().lower() in ('time', 'from', 'to', 'data') for tok in rows[0]):
        rows = rows[1:]

    times, frame_lengths = [], []
    ack_frames = data_frames = frag_frames = lost_data_frames = 0
    for row in rows:
        if len(row) < 3:
            continue
        ts = _parse_time_s(row[0])
        data_col = ' '.join(row[3:]).strip()
        # "To" column "-": no mote received the frame (collision, interference or range).
        no_receiver = row[2].strip() in ('', '-')
        length = None
        is_frag = False
        is_ack = 'ack' in data_col.lower() and 'frag' not in data_col.lower() and len(data_col) < 32

        lm = LEN_PREFIX_RE.match(data_col)
        if lm:
            length = int(lm.group(1))
            body = lm.group(2)
            tokens = _hex_bytes(body)
            is_ack = length <= 5 or bool(re.search(r'15\.4\s+A\b', body))
            is_frag = bool(FRAG_TEXT_RE.search(body)) or _is_fragment_hex(tokens)
        else:
            if 'frag1' in data_col.lower() or 'fragn' in data_col.lower() or 'fragment' in data_col.lower():
                is_frag = True
            for cell in row[3:]:
                c = cell.strip()
                if c.isdigit():
                    length = int(c)
                    break
            if length is None:
                tokens = [t for t in data_col.split() if HEX_BYTE_RE.match(t)]
                if len(tokens) >= 5:
                    length = len(tokens)
                    is_ack = length <= 5
                    is_frag = is_frag or _is_fragment_hex(tokens)

        if length is None:
            continue
        if ts is not None:
            times.append(ts)
        frame_lengths.append(length)
        if is_ack:
            ack_frames += 1
        else:
            data_frames += 1
            if is_frag:
                frag_frames += 1
            if no_receiver:
                lost_data_frames += 1

    total_frames = len(frame_lengths)
    total_mac_bytes = sum(frame_lengths)
    # IEEE 802.15.4 PHY header adds 6 B per frame (4B preamble + 1B SFD + 1B length).
    total_phy_bytes = total_mac_bytes + 6 * total_frames
    duration_s = (max(times) - min(times)) if len(times) >= 2 and max(times) > min(times) else None
    overhead_pct = None
    if app_payload_bytes is not None and total_phy_bytes > 0:
        overhead_pct = round(100.0 * max(0, total_phy_bytes - app_payload_bytes) / total_phy_bytes, 2)

    return dict(
        total_frames=total_frames,
        data_frames=data_frames,
        ack_frames=ack_frames,
        fragmented_frames=frag_frames,
        fragmentation_rate_pct=round(100.0 * frag_frames / data_frames, 2) if data_frames else 0.0,
        data_frames_without_receiver=lost_data_frames,
        no_receiver_pct=round(100.0 * lost_data_frames / data_frames, 2) if data_frames else 0.0,
        total_mac_bytes=total_mac_bytes,
        total_phy_bytes=total_phy_bytes,
        app_payload_bytes=app_payload_bytes,
        protocol_overhead_pct=overhead_pct,
        duration_s=round(duration_s, 3) if duration_s else None,
        radio_throughput_Bps=round(total_phy_bytes / duration_s, 2) if duration_s else None,
        radio_frames_per_s=round(total_frames / duration_s, 3) if duration_s else None,
    )


def summarize_mote_log(text: str, etx_divisor: float | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    actuator_rows, netstat_rows = parse_mote_log(text)
    act_counts = Counter(r['result'] for r in actuator_rows)

    raw_etx = [float(r['etx']) for r in netstat_rows if isinstance(r.get('etx'), (int, float))]
    if etx_divisor is None:
        # Contiki RPL stores ETX in fixed-point units of 128 (= 1.0) or 100.
        divisor = 128.0 if any(v >= 64.0 for v in raw_etx) else 1.0
    else:
        divisor = float(etx_divisor)
    etx_vals = [v / divisor for v in raw_etx]

    ranks = [float(r['rank']) for r in netstat_rows if isinstance(r.get('rank'), (int, float))]
    queues = [float(r[k]) for r in netstat_rows for k in ('queue', 'queue_occ', 'mac_queue')
              if isinstance(r.get(k), (int, float))]
    mac_retx = [int(r[k]) for r in netstat_rows for k in ('mac_retx', 'retx')
                if isinstance(r.get(k), (int, float))]

    parents_by_mote: dict[Any, list[str]] = defaultdict(list)
    for r in netstat_rows:
        if 'parent' in r:
            parents_by_mote[r.get('mote_id')].append(str(r['parent']))
    parent_switches = sum(
        sum(1 for a, b in zip(seq, seq[1:]) if a != b)
        for seq in parents_by_mote.values()
    )

    summary = dict(
        # The current node firmware prints no [NETSTAT] lines (nullmac + nullrdc has
        # no MAC queue and no link-layer ACKs), so ETX, rank, parent and queue stay
        # empty until a firmware prints "[NETSTAT] parent=.. etx=.. rank=.. queue=..".
        netstat_available=bool(netstat_rows),
        actuator_events=len(actuator_rows),
        actuator_results=dict(act_counts),
        netstat_samples=len(netstat_rows),
        etx_divisor_used=divisor,
        etx=sample_stats(etx_vals),
        rpl_rank=sample_stats(ranks),
        parent_switches=parent_switches,
        queue_occupancy=sample_stats(queues),
        mac_retransmissions_max=max(mac_retx) if mac_retx else None,
    )
    return summary, netstat_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mote-log', type=Path, default=None)
    parser.add_argument('--powertracker', type=Path, default=None)
    parser.add_argument('--radiologger', type=Path, default=None)
    parser.add_argument('--probe-summary', type=Path, default=None,
                        help='Optional network_probe summary.json to supply confirmed payload bytes.')
    parser.add_argument('--app-payload-bytes', type=int, default=None)
    parser.add_argument('--etx-divisor', type=float, default=None,
                        help='Override Contiki ETX fixed-point divisor (default: auto 128 or 1).')
    parser.add_argument('--out', type=Path, required=True,
                        help='Output directory (can be the network_probe run folder itself).')
    args = parser.parse_args()

    if not any((args.mote_log, args.powertracker, args.radiologger)):
        parser.error('Provide at least one of --mote-log, --powertracker, --radiologger')

    app_bytes = args.app_payload_bytes
    if app_bytes is None and args.probe_summary and args.probe_summary.is_file():
        ps = json.loads(args.probe_summary.read_text(encoding='utf-8'))
        if ps.get('goodput_payload_Bps') is not None and ps.get('elapsed_s') is not None:
            app_bytes = int(round(ps['goodput_payload_Bps'] * ps['elapsed_s']))

    args.out.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {}

    if args.mote_log:
        mote_summary, netstat_rows = summarize_mote_log(
            args.mote_log.read_text(encoding='utf-8-sig', errors='replace'),
            etx_divisor=args.etx_divisor,
        )
        result['mote'] = mote_summary
        if netstat_rows:
            write_csv(args.out / 'mote_netstat.csv', netstat_rows)

    if args.powertracker:
        pt = parse_powertracker(args.powertracker.read_text(encoding='utf-8-sig', errors='replace'))
        result['powertracker'] = pt
        if pt['nodes']:
            write_csv(args.out / 'powertracker.csv', pt['nodes'])

    if args.radiologger:
        result['radiologger'] = parse_radiologger(
            args.radiologger.read_text(encoding='utf-8-sig', errors='replace'),
            app_payload_bytes=app_bytes,
        )

    (args.out / 'cooja_metrics.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(args.out / 'cooja_metrics.json')


if __name__ == '__main__':
    main()
