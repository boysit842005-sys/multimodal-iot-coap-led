"""Per-device command sequence numbers for the /actuator protocol v3.

The node applies a PUT "seq,command_id,ON|OFF" only if seq is newer than the
last applied seq (RFC 1982 serial arithmetic on 32 bits) and answers 4.12
otherwise. The node forgets its last seq only when it reboots, so numbers are
seeded from wall-clock milliseconds: a new host session then still sends
numbers newer than those of an earlier session. Inside one session, a clock
step backwards is absorbed by counting up from the last number.

Limits: commands to one node must be less than 2**31 ms (~24.8 days) apart,
and tools on different machines (Windows host, Ubuntu VM) share one node only
if their clocks agree; otherwise the node answers 4.12 (stale) until the
lagging clock catches up.
"""
import threading
import time

SEQ_MODULUS = 1 << 32
PROTOCOL_VERSION = 3


def seq_newer(a, b):
    """True if a is newer than b, exactly as the node compares them."""
    return 0 < (a - b) % SEQ_MODULUS < SEQ_MODULUS // 2


class SequenceAllocator:
    def __init__(self, clock=time.time):
        self._clock = clock
        self._last = {}
        self._lock = threading.Lock()

    def next(self, device_id):
        with self._lock:
            seq = int(self._clock() * 1000) % SEQ_MODULUS
            last = self._last.get(device_id)
            if last is not None and not seq_newer(seq, last):
                seq = (last + 1) % SEQ_MODULUS
            self._last[device_id] = seq
            return seq
