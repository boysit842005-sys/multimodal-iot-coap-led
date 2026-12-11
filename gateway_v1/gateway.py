"""HTTP-to-CoAP lab gateway. Python 3.4+, standard library only.

Requests run in parallel threads; a per-device lock keeps at most one CoAP
exchange per node, so a slow node never delays commands to the other nodes.
"""
import argparse
import re
import ipaddress
import hmac
from pathlib import Path
import json
import os
import random
import socket
import struct
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

# Logical device IDs 1/2/3 are Cooja motes 4/5/6 in contiki_v1/multimodal-v3.csc
# (Sky mote N has IID 212:740N:N:N0N). Override with --nodeN if the simulation differs.
NODE_ADDRESSES = {1: "aaaa::212:7404:4:404", 2: "aaaa::212:7405:5:505", 3: "aaaa::212:7406:6:606"}
# /actuator protocol v3: PUT "seq,command_id,ON|OFF". seq is assigned by the
# sender, increasing per device; the node applies only newer seq (RFC 1982).
PROTOCOL = 3
MAX_SEQ = 0xFFFFFFFF
CODE_CHANGED = 68                # 2.04
CODE_STALE = (4 << 5) | 12       # 4.12: node already applied a newer seq
# CON retransmission (RFC 7252 4.8): first wait ACK_TIMEOUT * [1, 1.5] = 2..3 s,
# doubled each time, at most MAX_RETRANSMIT retransmissions. The gateway also
# stops at its own deadline (--coap-timeout), which caps how many are sent:
# 10 s allows 2; all 4 need about 47 s (see retransmissions_before()).
ACK_TIMEOUT_RANGE = (2.0, 3.0)
MAX_RETRANSMIT = 4
DEFAULT_COAP_TIMEOUT = 10.0
MAX_COAP_TIMEOUT = 93.0          # RFC 7252 MAX_TRANSMIT_WAIT
SETTINGS = Path(__file__).resolve().with_name('gateway_settings.json')

def validate_nodes(nodes):
    if not isinstance(nodes, dict) or set(map(str,nodes)) != {'1','2','3'}:
        raise ValueError('Configure exactly devices 1, 2, 3')
    result = {}
    for k,v in nodes.items():
        ip = ipaddress.IPv6Address(v)
        if ip.is_unspecified or ip.is_multicast or ip.is_loopback or ip.is_link_local or ip.ipv4_mapped:
            raise ValueError('Use routed IPv6, for example aaaa::..., not fe80::')
        result[int(k)] = str(ip)
    if len(set(result.values())) != 3:
        raise ValueError('Each device must have a different IPv6')
    return result

def persist_settings(nodes, token):
    temp = SETTINGS.with_suffix('.tmp')
    with temp.open('w') as f:
        json.dump({'nodes': nodes, 'setup_token': token}, f, indent=2)
    os.replace(str(temp), str(SETTINGS))
    try:
        os.chmod(str(SETTINGS), 0o600)
    except OSError:
        pass

def coap_get(address, timeout=3.0, port=5683):
    """NON GET /actuator. Sent once more at half the timeout if unanswered (a GET
    has no side effect, so a repeat is safe)."""
    mid, token = os.urandom(2), os.urandom(4)
    packet = b'\x54\x01' + mid + token + b'\xb8actuator'
    sock = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
    deadline=time.monotonic()+timeout
    resend_at=time.monotonic()+timeout/2.0
    try:
        sock.connect((address,port))
        sock.send(packet)
        while True:
            now=time.monotonic()
            if now>=deadline:
                raise socket.timeout()
            if resend_at is not None and now>=resend_at:
                sock.send(packet)
                resend_at=None
            wake=deadline if resend_at is None else min(deadline,resend_at)
            sock.settimeout(max(0.001,wake-now))
            try:
                data=sock.recv(4096)
            except socket.timeout:
                continue
            try:
                kind,code,rmid,rtoken,options,payload=parse_packet(data)
            except ValueError:
                continue
            if rtoken!=token or kind not in (0,1) or code<64:
                continue
            if kind==0:
                sock.send(b'\x60\x00'+rmid)
            ok=code==69 and payload in (b'ON',b'OFF')
            return {'online':ok,'state':payload.decode('utf-8',errors='replace'),
                    'coap_code':'{0}.{1:02d}'.format(code>>5,code&31)}
    except OSError as exc:
        return {'online':False,'error':str(exc)}
    finally:
        sock.close()



MAX_COMMAND_ID = 40

def validate_command_id(command_id):
    if not isinstance(command_id, str) or re.match(r'\A[A-Za-z0-9_-]{1,40}\Z', command_id) is None:
        raise ValueError('command_id: 1..40 ASCII letters, digits, underscore or hyphen')
    return command_id


def retransmissions_before(timeout, first_wait):
    """Retransmissions coap_put sends before `timeout` s if the first wait is `first_wait` s."""
    count, at, delay = 0, 0.0, first_wait
    while count < MAX_RETRANSMIT and at + delay < timeout:
        at += delay
        delay *= 2
        count += 1
    return count


def retransmission_range(timeout):
    """(fewest, most) retransmissions possible within `timeout`, over the random first wait."""
    return (retransmissions_before(timeout, ACK_TIMEOUT_RANGE[1]),
            retransmissions_before(timeout, ACK_TIMEOUT_RANGE[0]))


def validate_seq(seq):
    if type(seq) is not int or not 0 <= seq <= MAX_SEQ:
        raise ValueError('seq: integer 0..4294967295, increasing per device (protocol 3)')
    return seq


def parse_packet(data):
    if len(data) < 4 or data[0] >> 6 != 1 or data[0] & 15 > 8:
        raise ValueError("Invalid CoAP header")
    kind, code, mid = (data[0] >> 4) & 3, data[1], data[2:4]
    end = 4 + (data[0] & 15)
    if end > len(data):
        raise ValueError("Truncated token")
    token, index, number, options = data[4:end], end, 0, {}
    payload = b""
    while index < len(data):
        first = data[index]
        index += 1
        if first == 255:
            if index == len(data):
                raise ValueError("Empty payload marker")
            payload = data[index:]
            break
        values = []
        for nibble in (first >> 4, first & 15):
            if nibble == 15:
                raise ValueError("Invalid option")
            size = 1 if nibble == 13 else 2 if nibble == 14 else 0
            if index + size > len(data):
                raise ValueError("Truncated option")
            if size == 1:
                value = 13 + data[index]
            elif size == 2:
                value = 269 + struct.unpack("!H", data[index:index + 2])[0]
            else:
                value = nibble
            values.append(value)
            index += size
        delta, length = values
        if index + length > len(data):
            raise ValueError("Truncated option value")
        number += delta
        options.setdefault(number, []).append(data[index:index + length])
        index += length
    return kind, code, mid, token, options, payload


def coap_put(address, action, command_id, seq, timeout=10.0, port=5683):
    """One CON PUT; bounded exponential retransmission, no application retry."""
    validate_command_id(command_id)
    validate_seq(seq)
    if action not in ('ON', 'OFF'):
        raise ValueError('Invalid action')
    request_body = '{0},{1},{2}'.format(seq, command_id, action).encode('ascii')
    expected_body = (command_id + ',' + action).encode('ascii')
    mid, token = os.urandom(2), os.urandom(4)
    packet = (b"\x44\x03" + mid + token + b"\xb8actuator\x10\xff"
              + request_body)
    started = time.monotonic()
    deadline = started + timeout
    delay = random.uniform(*ACK_TIMEOUT_RANGE)
    retransmissions, acknowledged = 0, False
    sock = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
    try:
        sock.connect((address, port))
        sock.send(packet)
        next_send = time.monotonic() + delay
        while True:
            now = time.monotonic()
            if now >= deadline:
                return {"status": "unknown", "executed": None,
                        "error": "CoAP timeout; node may have applied command",
                        "coap_elapsed_ms": round((now - started) * 1000, 1),
                        "retransmissions": retransmissions}
            if not acknowledged and now >= next_send:
                if retransmissions >= MAX_RETRANSMIT:
                    next_send = deadline
                else:
                    sock.send(packet)  # Identical MID, token and body.
                    retransmissions += 1
                    delay *= 2
                    next_send = time.monotonic() + delay
            wake = deadline if acknowledged else min(deadline, next_send)
            sock.settimeout(max(0.001, wake - time.monotonic()))
            try:
                data = sock.recv(4096)
            except socket.timeout:
                continue
            try:
                kind, code, reply_mid, reply_token, options, body = parse_packet(data)
            except ValueError:
                continue
            if kind == 3 and code == 0 and reply_mid == mid and len(data) == 4:
                return {"status": "reset", "executed": None, "error": "CoAP Reset",
                        "coap_elapsed_ms": round((time.monotonic() - started) * 1000, 1),
                        "retransmissions": retransmissions}
            if kind == 2 and reply_mid == mid and code == 0 and len(data) == 4:
                acknowledged = True  # Empty ACK is NOT execution success.
                continue
            if code >> 5 not in (2, 4, 5) or reply_token != token or kind == 3:
                continue
            if kind == 2 and reply_mid != mid:
                continue
            if kind == 0:
                sock.send(b"\x60\x00" + reply_mid)
            # This endpoint returns tiny text/plain bodies; no blockwise support.
            unsupported = (any(n % 2 and n not in (23, 27) for n in options)
                           or 23 in options or 27 in options
                           or (12 in options and options[12] not in ([b""], [b"\x00"])))
            node_id = None
            state = None
            try:
                node_id, state = body.decode('ascii').split(',')
                validate_command_id(node_id)
                if state not in ('ON','OFF'):
                    raise ValueError('Invalid state')
            except (UnicodeError, ValueError):
                node_id, state = None, None
            id_verified = node_id == command_id
            if code == CODE_CHANGED and body == expected_body and id_verified and not unsupported:
                status, executed = "executed", True
            elif code == CODE_STALE and id_verified and not unsupported:
                # Not applied; "state" is the node's real state after its newer command.
                status, executed = "stale", False
            elif code >> 5 == 4 and code != CODE_STALE:
                # 4.00 malformed / ID conflict, 4.04 ...: the node refused the request.
                status, executed = "rejected", False
            else:
                status, executed = "unconfirmed", None
            return {"status": status, "executed": executed,
                    "coap_code": "{0}.{1:02d}".format(code >> 5, code & 31),
                    "state": state,
                    "node_command_id": node_id,
                    "command_id_verified": id_verified,
                    "node_payload": body.decode("utf-8", errors="replace"),
                    "coap_elapsed_ms": round((time.monotonic() - started) * 1000, 1),
                    "retransmissions": retransmissions}
    except OSError as exc:
        return {"status": "unknown", "executed": None, "error": str(exc),
                "retransmissions": retransmissions}
    finally:
        sock.close()


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    # http.server.ThreadingHTTPServer only exists from Python 3.7.
    daemon_threads = True


class GatewayHandler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(5)

    def reply(self, status, result):
        body = json.dumps(result).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except OSError:
            pass  # Preserve cached result even if Windows disconnected.

    def do_GET(self):
        if self.path == '/nodes/status':
            result={str(d):dict(coap_get(ip,port=self.server.coap_port),address=ip)
                    for d,ip in sorted(self.server.nodes.items())}
            self.reply(200, {'nodes':result})
            return
        if self.path != "/health":
            self.reply(404, {"error": "Unknown path"})
            return
        self.reply(200, {"status": "running", "mode": "coap", "protocol": PROTOCOL,
                         "devices": self.server.nodes, "command_id_echo": True,
                         "max_command_id_length": MAX_COMMAND_ID, "max_seq": MAX_SEQ,
                         "coap_timeout_s": self.server.coap_timeout,
                         "coap_retransmissions_within_timeout":
                             list(retransmission_range(self.server.coap_timeout))})

    def do_POST(self):
        if self.path == '/config':
            if not hmac.compare_digest(self.headers.get('X-Setup-Token',''), self.server.setup_token):
                self.reply(403, {'error':'Setup token does not match; see gateway terminal'})
                return
            try:
                if self.headers.get('Transfer-Encoding'):
                    raise ValueError('Unsupported transfer encoding')
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=4096:
                    raise ValueError('Invalid body length')
                value=json.loads(self.rfile.read(size).decode('utf-8'))
                nodes=validate_nodes(value.get('nodes'))
                persist_settings(nodes,self.server.setup_token)
                self.server.nodes=nodes
                self.reply(200, {'saved':True,'devices':nodes})
            except (ValueError,TypeError,AttributeError,OSError) as exc:
                self.reply(400, {'error':str(exc)})
            return
        if self.path != "/command":
            self.reply(404, {"error": "Unknown path"})
            return
        try:
            if self.headers.get("Transfer-Encoding"):
                raise ValueError("Transfer-Encoding unsupported")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096:
                raise ValueError("Body must contain 1-4096 bytes")
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("Incomplete body")
            cmd = json.loads(raw.decode("utf-8"))
            if not isinstance(cmd, dict):
                raise ValueError("Expected JSON object")
            device, action, cid = cmd.get("device_id"), cmd.get("action"), cmd.get("command_id")
            seq = cmd.get("seq")
            if type(device) is not int or device not in (1, 2, 3):
                raise ValueError("device_id must be 1, 2 or 3")
            if action not in ("ON", "OFF"):
                raise ValueError("action must be ON or OFF")
            validate_command_id(cid)
            if seq is None:
                raise ValueError("seq is required by protocol 3; update the sender")
            validate_seq(seq)
        except (ValueError, UnicodeError, OSError) as exc:
            self.reply(400, {"error": str(exc)})
            return
        nodes = self.server.nodes
        if device not in nodes:
            self.reply(422, {"error": "Device address is not configured",
                             "device_id": device, "executed": False})
            return
        status, result = self.execute(nodes[device], device, action, cid, seq)
        self.reply(status, result)

    def execute(self, address, device, action, cid, seq):
        """Return (HTTP status, body). At most one CoAP exchange per device at a time;
        a repeated command_id waits for the first request and gets its cached result.
        node_lock_wait_ms: time this request queued behind another exchange with
        the same node (the gateway's per-node queue)."""
        server = self.server
        queued = time.monotonic()
        with server.node_locks[device]:
            lock_wait_ms = round((time.monotonic() - queued) * 1000, 1)
            with server.cache_lock:
                cached = server.cache.get(cid)
                busy = cached is None and cid in server.inflight
                if cached is None and not busy:
                    server.inflight.add(cid)
            if busy:
                return 409, {"error": "command_id is in progress for another device"}
            if cached is not None:
                old_command, http_code, result = cached
                if old_command != (device, action, seq):
                    return 409, {"error": "command_id reused for a different command"}
                replay = dict(result)
                replay["duplicate"] = True
                replay["node_lock_wait_ms"] = lock_wait_ms
                return http_code, replay
            try:
                print("[RECEIVED] seq={0}, id={1}, device_id={2}, action={3}".format(
                    seq, cid, device, action), flush=True)
                result = coap_put(address, action, cid, seq, timeout=server.coap_timeout,
                                  port=server.coap_port)
                result.update({"command_id": cid, "device_id": device, "action": action,
                               "seq": seq, "duplicate": False,
                               "node_lock_wait_ms": lock_wait_ms})
                if result["executed"] is True:
                    status = 200
                elif result["status"] == "stale":
                    status = 412  # Mirrors CoAP 4.12: definitely not applied.
                elif result["status"] == "unknown":
                    status = 504
                else:
                    status = 502
                with server.cache_lock:
                    server.cache[cid] = ((device, action, seq), status, dict(result))
                    while len(server.cache) > 512:
                        server.cache.popitem(last=False)
            finally:
                with server.cache_lock:
                    server.inflight.discard(cid)
        print("[RESULT] " + json.dumps(result), flush=True)
        return status, result


def make_server(host="0.0.0.0", port=8000, nodes=None, timeout=DEFAULT_COAP_TIMEOUT, coap_port=5683):
    server = ThreadingHTTPServer((host, port), GatewayHandler)
    server.nodes = dict(NODE_ADDRESSES if nodes is None else nodes)
    server.coap_timeout = timeout
    server.coap_port = coap_port  # nodes' CoAP port (tests use a free one)
    server.cache = OrderedDict()
    server.cache_lock = threading.Lock()
    server.inflight = set()
    server.node_locks = dict((d, threading.Lock()) for d in (1, 2, 3))
    return server


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--host',default='0.0.0.0')
    parser.add_argument('--port',type=int,default=8000)
    for d in (1,2,3):
        parser.add_argument('--node'+str(d),default=None)
    parser.add_argument('--coap-timeout',type=float,default=DEFAULT_COAP_TIMEOUT,
                        help='Deadline per CoAP PUT in seconds (3..93). It caps the '
                             'retransmissions: 10 s allows 2, about 47 s allows all 4.')
    args=parser.parse_args()
    if not 3 <= args.coap_timeout <= MAX_COAP_TIMEOUT:
        parser.error('--coap-timeout must be between 3 and {0:g} seconds'.format(MAX_COAP_TIMEOUT))
    config={}
    if SETTINGS.exists():
        with SETTINGS.open('r') as f:
            config=json.load(f)
    # Precedence: built-in defaults < non-empty values in the settings file
    # < --nodeN arguments. Validate only once, after all sources are merged,
    # so an empty settings file cannot crash the first run.
    nodes=dict(NODE_ADDRESSES)
    for k,v in (config.get('nodes') or {}).items():
        if isinstance(v,str) and v.strip():
            nodes[int(k)]=v.strip()
    for d in (1,2,3):
        value=getattr(args,'node'+str(d))
        if value is not None:
            nodes[d]=value
    nodes=validate_nodes(nodes)
    token = config.get('setup_token') or ''.join(
    '{:02x}'.format(b) for b in os.urandom(16)
)
    persist_settings(nodes,token)
    server=make_server(args.host,args.port,nodes,timeout=args.coap_timeout)
    server.setup_token=token
    fewest, most = retransmission_range(args.coap_timeout)
    print('Gateway ready on port {0}'.format(args.port),flush=True)
    print('CoAP deadline {0:g} s: {1}-{2} retransmissions (RFC 7252 allows {3}); '
          'the host --gateway-timeout must be at least {4:g} s'.format(
              args.coap_timeout, fewest, most, MAX_RETRANSMIT, args.coap_timeout + 2), flush=True)
    print('ONE-TIME SETUP TOKEN: '+token,flush=True)
    print('Devices: '+json.dumps(nodes),flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
