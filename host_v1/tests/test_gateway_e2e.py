"""Host GatewaySender -> gateway.py (real code) -> fake CoAP node on [::1].

The fake node re-implements resources/res-actuator.c (protocol v3): 4-entry id
cache, RFC 1982 seq check, 2.04 / 4.12 / 4.00 replies. Command ids starting
with 'slow' are answered after 1.5 s, ids starting with 'drop' never.
"""
import json
import socket
import threading
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import pytest

gateway = pytest.importorskip('gateway')
from command_seq import SequenceAllocator, seq_newer  # noqa: E402
from main import GatewaySender  # noqa: E402

SLOW_S = 1.5


class FakeNode(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.sock = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
        self.sock.bind(('::1', 0))
        self.port = self.sock.getsockname()[1]
        self.led, self.cache, self.slot, self.last_seq = 'OFF', [None] * 4, 0, None
        self.log, self.lock = [], threading.Lock()

    def put(self, payload):
        try:
            seq_s, cid, action = payload.decode('ascii').split(',')
            seq = int(seq_s)
            if action not in ('ON', 'OFF') or not 0 <= seq <= 0xFFFFFFFF:
                raise ValueError
        except (ValueError, UnicodeError):
            return 128, b'Use seq,id,ON or seq,id,OFF', ''
        with self.lock:
            for entry in self.cache:
                if entry and entry[0] == cid:
                    if entry[1:] != (action, seq):
                        self.log.append((seq, cid, 'conflict'))
                        return 128, b'ID conflict', cid
                    self.log.append((seq, cid, 'dup'))
                    return 68, (cid + ',' + self.led).encode(), cid
            if self.last_seq is not None and not seq_newer(seq, self.last_seq):
                self.log.append((seq, cid, 'stale'))
                return (4 << 5) | 12, (cid + ',' + self.led).encode(), cid
            self.led, self.last_seq = action, seq
            self.cache[self.slot] = (cid, action, seq)
            self.slot = (self.slot + 1) % 4
            self.log.append((seq, cid, 'applied'))
            return 68, (cid + ',' + self.led).encode(), cid

    def run(self):
        while True:
            try:
                data, peer = self.sock.recvfrom(4096)
            except ConnectionResetError:
                continue  # Windows: ICMP port unreachable from an earlier late reply
            except OSError:
                return
            kind, code, mid, token, options, payload = gateway.parse_packet(data)
            if kind not in (0, 1):          # Erbium answers CON with ACK, NON with NON
                continue
            if code == 1:
                rcode, body, cid = 69, self.led.encode(), ''
            else:
                rcode, body, cid = self.put(payload)
            if cid.startswith('drop'):
                continue
            header = 0x60 if kind == 0 else 0x50
            reply_mid = mid if kind == 0 else bytes([mid[0] ^ 0xFF, mid[1]])
            reply = bytes([header | len(token), rcode]) + reply_mid + token + b'\xc0\x20\xff' + body
            delay = SLOW_S if cid.startswith('slow') else 0.0
            threading.Timer(delay, self.sock.sendto, (reply, peer)).start()

    def applied(self, cid):
        return [entry for entry in self.log if entry[1] == cid and entry[2] == 'applied']


@pytest.fixture(scope='module')
def system():
    node = FakeNode()
    node.start()
    server = gateway.make_server('127.0.0.1', 0, nodes={1: '::1', 2: '::1', 3: '::1'},
                                 timeout=4.0, coap_port=node.port)
    server.setup_token = 't'
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield node, 'http://127.0.0.1:%d' % server.server_address[1]
    server.shutdown()
    node.sock.close()


def post(url, body):
    request = Request(url + '/command', data=json.dumps(body).encode(),
                      headers={'Content-Type': 'application/json'}, method='POST')
    try:
        response = build_opener(ProxyHandler({})).open(request, timeout=30)
    except HTTPError as exc:
        response = exc
    with response:
        return response.code, json.loads(response.read().decode())


def timed_post(url, body, out, key):
    started = time.monotonic()
    out[key] = post(url, body) + (time.monotonic() - started,)


def now_ms():
    return time.monotonic_ns() / 1e6


def run_one(sender, row, wait=12):
    sender.submit(row)
    end = time.monotonic() + wait
    while time.monotonic() < end:
        done = [r for r in sender.drain() if r['transport_status'] != 'sent']
        if done:
            return done[-1]
        time.sleep(.02)
    raise AssertionError('no result')


# ---- protocol v3 ------------------------------------------------------------
def test_health_and_default_addresses(system):
    _, url = system
    health = json.loads(build_opener(ProxyHandler({})).open(url + '/health').read())
    assert health['protocol'] == 3 and health['coap_timeout_s'] == 4.0
    assert gateway.NODE_ADDRESSES == {1: 'aaaa::212:7404:4:404', 2: 'aaaa::212:7405:5:505',
                                      3: 'aaaa::212:7406:6:606'}
    assert gateway.retransmission_range(10) == (2, 2)


def test_put_stale_conflict_and_cache(system):
    node, url = system
    assert post(url, dict(command_id='a1', device_id=1, action='ON'))[0] == 400   # no seq
    code, r = post(url, dict(command_id='a1', device_id=1, action='ON', seq=100))
    assert code == 200 and r['executed'] and r['seq'] == 100 and r['coap_code'] == '2.04'
    code, r = post(url, dict(command_id='a1', device_id=1, action='ON', seq=100))
    assert code == 200 and r['duplicate']
    assert post(url, dict(command_id='a1', device_id=1, action='ON', seq=101))[0] == 409
    code, r = post(url, dict(command_id='b1', device_id=1, action='OFF', seq=50))
    assert code == 412 and r['status'] == 'stale' and r['state'] == 'ON' and node.led == 'ON'
    direct = gateway.coap_put('::1', 'OFF', 'a1', 102, timeout=4, port=node.port)
    assert direct['status'] == 'rejected' and direct['coap_code'] == '4.00'


# ---- concurrency (L7) --------------------------------------------------------
def test_devices_in_parallel_one_exchange_per_device(system):
    node, url = system
    res = {}
    t = threading.Thread(target=timed_post, args=(url, dict(command_id='slow-p1', device_id=1,
                                                            action='OFF', seq=200), res, 'slow'))
    t.start(); time.sleep(.2)
    timed_post(url, dict(command_id='fast-p2', device_id=2, action='ON', seq=201), res, 'fast')
    assert res['fast'][0] == 200 and res['fast'][2] < 1.0
    t.join()
    assert res['slow'][0] == 200 and res['slow'][2] >= SLOW_S - .1

    res = {}
    body = dict(command_id='slow-p3', device_id=3, action='ON', seq=202)
    threads = [threading.Thread(target=timed_post, args=(url, body, res, k)) for k in 'ab']
    for t in threads: t.start()
    for t in threads: t.join()
    assert len(node.applied('slow-p3')) == 1
    assert sorted(r[1]['duplicate'] for r in res.values()) == [False, True]


# ---- host sender (L5, A7, A8) --------------------------------------------------
def test_unknown_does_not_block_the_device(system):
    node, url = system
    sender = GatewaySender(url, [1, 2, 3], timeout=8.0)
    sender.check_health(); sender.start()
    first = run_one(sender, dict(output_id='drop-u1', device_id=3, action='OFF', decided_ms=now_ms()))
    assert first['transport_status'] == 'unknown' and first['response']['retransmissions'] >= 1
    second = run_one(sender, dict(output_id='after-u1', device_id=3, action='OFF', decided_ms=now_ms()))
    assert second['transport_status'] == 'executed'
    assert sender.close() == ([], False)


def test_stale_reports_the_real_state(system):
    node, url = system
    good = GatewaySender(url, [1, 2, 3], timeout=8.0); good.start()
    assert run_one(good, dict(output_id='st-1', device_id=1, action='OFF',
                              decided_ms=now_ms()))['transport_status'] == 'executed'
    lagging = GatewaySender(url, [1, 2, 3], timeout=8.0,
                            seq_allocator=SequenceAllocator(clock=lambda: time.time() - 3600))
    lagging.start()
    r = run_one(lagging, dict(output_id='st-2', device_id=1, action='ON', decided_ms=now_ms()))
    assert r['transport_status'] == 'stale' and r['response']['state'] == 'OFF' and node.led == 'OFF'
    good.close(); lagging.close()


def test_host_refuses_too_short_gateway_timeout(system):
    _, url = system
    with pytest.raises(ValueError, match='gateway-timeout'):
        GatewaySender(url, [1, 2, 3], timeout=5.0).check_health()


def test_state_sync_reads_the_leds(system):
    node, url = system
    sender = GatewaySender(url, [1, 2, 3], timeout=8.0)
    states = sender.fetch_states()
    assert states == {1: node.led, 2: node.led, 3: node.led}   # one fake node behind all three


def test_old_commands_expire_only_when_coalescing():
    """fcfs baseline (no coalescing) must send every decision, however late."""
    old = now_ms() - 5000                                 # decided 5 s ago
    results = {}
    for coalesce, max_age in ((True, 1500.0), (False, None)):
        sender = GatewaySender('http://127.0.0.1:9', [1], max_age_ms=max_age, coalesce=coalesce)
        sender._request = lambda command: ('executed', 200, {})
        sender.start()
        results[coalesce] = run_one(sender, dict(output_id=f'old-{coalesce}', device_id=1,
                                                 action='ON', decided_ms=old))['transport_status']
        sender.close()
    assert results == {True: 'expired_before_send', False: 'executed'}


def test_coalescing_vs_in_order_sending():
    rows = [dict(output_id=f'c{i}', device_id=1, action='ON' if i % 2 else 'OFF',
                 decided_ms=now_ms()) for i in range(3)]
    coalescing = GatewaySender('http://127.0.0.1:9', [1])         # threads not started
    previous = [coalescing.submit(r)[1] for r in rows]
    assert previous[0] is None and previous[1]['command']['command_id'] == 'c0'
    assert [i['command']['command_id'] for i in coalescing._pending[1]] == ['c2']
    ordered = GatewaySender('http://127.0.0.1:9', [1], coalesce=False)
    assert all(ordered.submit(r)[1] is None for r in rows)
    queued = list(ordered._pending[1])
    assert [i['command']['command_id'] for i in queued] == ['c0', 'c1', 'c2']
    assert all(seq_newer(b['command']['seq'], a['command']['seq']) for a, b in zip(queued, queued[1:]))
