"""Background CoAP traffic for the 'congested' condition. Python 3.4+, stdlib only.

Runs on the VM next to gateway.py (needs tunslip6 up). Sends NON GET /actuator
to the actuator nodes at a fixed aggregate rate. A GET has no side effect, so
the load never changes an LED or a node's seq; it only occupies the radio, the
border router and the node CPU, which is what congestion is. Every request has
its own token, so replies give the PDR and RTT of the background traffic.

  python3 load_gen.py --condition congested --seed 1 --pps 10 --duration 900

The log (JSON lines: config, one 'interval' line every --report-s, summary) is
written to --log-dir; by default the VMware shared folder results/load when it
exists, so the Windows compare_runs.py finds it.
"""
import argparse
import json
import os
import random
import select
import socket
import time

from gateway import NODE_ADDRESSES, SETTINGS, parse_packet, validate_nodes

SHARED_RESULTS = '/mnt/hgfs/send/send/results'


def build_get(mid, token, pad):
    """NON GET /actuator, optionally padded with a Uri-Query the node ignores."""
    packet = bytearray([0x50 | len(token), 0x01]) + mid + token + b'\xb8actuator'
    if pad > 0:
        query = b'p=' + b'x' * max(0, pad - 2)
        n = len(query)
        # Uri-Query is option 15: delta 15 - 11 = 4 after Uri-Path.
        if n < 13:
            packet += bytearray([0x40 | n])
        else:
            packet += bytearray([0x40 | 13, n - 13])
        packet += query
    return bytes(packet)


def node_addresses():
    nodes = dict(NODE_ADDRESSES)
    try:
        with open(str(SETTINGS)) as f:
            for k, v in (json.load(f).get('nodes') or {}).items():
                if isinstance(v, str) and v.strip():
                    nodes[int(k)] = v.strip()
    except (OSError, ValueError):
        pass
    return validate_nodes(nodes)


def stats(sent, received, rtts):
    rtts = sorted(rtts)

    def pct(q):
        if not rtts:
            return None
        i = (len(rtts) - 1) * q
        a = int(i)
        b = min(a + 1, len(rtts) - 1)
        return round(rtts[a] + (rtts[b] - rtts[a]) * (i - a), 1)
    return {'sent': sent, 'received': received,
            'pdr': round(received / float(sent), 4) if sent else None,
            'rtt_median_ms': pct(.5), 'rtt_p95_ms': pct(.95)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--condition', required=True, help='same label as the Cooja run, e.g. congested')
    p.add_argument('--seed', type=int, required=True, help='Cooja seed of this run (also seeds the schedule)')
    p.add_argument('--pps', type=float, default=10.0, help='aggregate requests per second (all nodes)')
    p.add_argument('--duration', type=float, default=0, help='seconds; 0 = until Ctrl+C')
    p.add_argument('--devices', type=int, nargs='+', choices=(1, 2, 3), default=[1, 2, 3])
    p.add_argument('--pattern', choices=('poisson', 'periodic'), default='poisson')
    p.add_argument('--pad', type=int, default=0,
                   help='extra Uri-Query bytes per request (0..60); larger frames, more fragmentation')
    p.add_argument('--reply-timeout', type=float, default=5.0)
    p.add_argument('--report-s', type=float, default=10.0)
    p.add_argument('--port', type=int, default=5683, help='nodes\' CoAP port')
    p.add_argument('--log-dir', default=None)
    p.add_argument('--nodes', default=None, help=argparse.SUPPRESS)  # tests: JSON {"1": "::1", ...}
    a = p.parse_args(argv)
    if not 0 < a.pps <= 200 or not 0 <= a.pad <= 60 or a.duration < 0:
        p.error('need 0 < --pps <= 200, 0 <= --pad <= 60, --duration >= 0')
    nodes = (dict((int(k), v) for k, v in json.loads(a.nodes).items()) if a.nodes
             else node_addresses())
    targets = [(d, nodes[d]) for d in a.devices]
    log_dir = a.log_dir or (os.path.join(SHARED_RESULTS, 'load') if os.path.isdir(SHARED_RESULTS)
                            else os.path.join(os.getcwd(), 'results', 'load'))
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, 'load_{0}_seed{1}.jsonl'.format(a.condition, a.seed))
    rng = random.Random(a.seed)
    sock = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
    sock.setblocking(False)
    outstanding = {}          # token -> (device, sent monotonic)
    totals = dict((d, [0, 0, []]) for d, _ in targets)
    window = dict((d, [0, 0, []]) for d, _ in targets)
    started = time.monotonic()
    end = started + a.duration if a.duration else None
    next_send = started
    next_report = started + a.report_s
    turn = 0
    with open(path, 'a') as log:
        def write(row):
            log.write(json.dumps(row) + '\n')
            log.flush()
        write({'type': 'config', 'condition': a.condition, 'seed': a.seed, 'pps': a.pps,
               'pattern': a.pattern, 'pad': a.pad, 'devices': a.devices,
               'nodes': dict((str(d), ip) for d, ip in targets),
               'started_unix': time.time(), 'reply_timeout_s': a.reply_timeout})
        print('Load: {0:g} req/s {1} to devices {2}; log {3}'.format(a.pps, a.pattern, a.devices, path),
              flush=True)
        try:
            while end is None or time.monotonic() < end:
                now = time.monotonic()
                if now >= next_send:
                    device, address = targets[turn % len(targets)]
                    turn += 1
                    token = os.urandom(4)
                    try:
                        sock.sendto(build_get(os.urandom(2), token, a.pad), (address, a.port))
                        outstanding[token] = (device, now)
                        totals[device][0] += 1
                        window[device][0] += 1
                    except OSError as exc:
                        print('send failed:', exc, flush=True)
                    gap = (rng.expovariate(a.pps) if a.pattern == 'poisson' else 1.0 / a.pps)
                    next_send = max(next_send + gap, now - 1.0)   # no burst after a stall
                for token in [t for t, (_, s) in outstanding.items() if now - s > a.reply_timeout]:
                    del outstanding[token]                        # lost
                if now >= next_report:
                    row = {'type': 'interval', 'elapsed_s': round(now - started, 1),
                           'by_device': dict((str(d), stats(*v)) for d, v in window.items())}
                    write(row)
                    print('t={0:.0f}s '.format(now - started) + ' '.join(
                        'dev{0} {1}/{2}'.format(d, v[1], v[0]) for d, v in sorted(window.items())), flush=True)
                    window = dict((d, [0, 0, []]) for d, _ in targets)
                    next_report += a.report_s
                wake = min(next_send, next_report) - time.monotonic()
                readable, _, _ = select.select([sock], [], [], max(0.0, min(wake, 0.05)))
                while readable:
                    try:
                        data, peer = sock.recvfrom(2048)
                    except (BlockingIOError, InterruptedError):
                        break
                    except OSError:
                        break
                    try:
                        kind, code, mid, token, options, payload = parse_packet(data)
                    except ValueError:
                        continue
                    if kind == 0:                                  # CON reply: acknowledge it
                        try:
                            sock.sendto(b'\x60\x00' + mid, peer)
                        except OSError:
                            pass
                    entry = outstanding.pop(token, None)
                    if entry is None or code < 64:
                        continue
                    device, sent_at = entry
                    rtt = (time.monotonic() - sent_at) * 1000
                    for table in (totals, window):
                        table[device][1] += 1
                        table[device][2].append(rtt)
        except KeyboardInterrupt:
            pass
        finally:
            # Replies still in flight count as lost only after --reply-timeout.
            linger = time.monotonic() + min(a.reply_timeout, 2.0)
            while outstanding and time.monotonic() < linger:
                readable, _, _ = select.select([sock], [], [], 0.05)
                if not readable:
                    continue
                try:
                    data, _ = sock.recvfrom(2048)
                    kind, code, mid, token, options, payload = parse_packet(data)
                except (OSError, ValueError):
                    continue
                entry = outstanding.pop(token, None)
                if entry is not None and code >= 64:
                    totals[entry[0]][1] += 1
                    totals[entry[0]][2].append((time.monotonic() - entry[1]) * 1000)
            sock.close()
            all_rtt = [r for v in totals.values() for r in v[2]]
            summary = {'type': 'summary', 'condition': a.condition, 'seed': a.seed, 'pps': a.pps,
                       'duration_s': round(time.monotonic() - started, 1),
                       'total': stats(sum(v[0] for v in totals.values()),
                                      sum(v[1] for v in totals.values()), all_rtt),
                       'by_device': dict((str(d), stats(*v)) for d, v in totals.items())}
            write(summary)
            print('Summary:', json.dumps(summary['total']), flush=True)
    return path


if __name__ == '__main__':
    main()
