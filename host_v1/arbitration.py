"""Bounded decision-level fusion. Call from one event loop; all times are ms."""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from itertools import count
from typing import Any, Callable, Mapping

SOURCES = ('voice', 'gesture')
ACTIONS = ('ON', 'OFF')
# fcfs:     baseline, no arbitration: every recognized command is decided at once.
# fusion:   group by device/time, sum signed log-odds; a close conflict is AMBIGUOUS.
# priority: as fusion, but a voice/gesture conflict follows priority_source.
POLICIES = ('fcfs', 'fusion', 'priority')


def _number(value: Any, name: str, lower: float = -math.inf,
            upper: float = math.inf) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a finite number')
    value = float(value)
    if not math.isfinite(value) or not lower <= value <= upper:
        raise ValueError(f'invalid {name}')
    return value


def _identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 128:
        raise ValueError(f'{name} must contain 1..128 characters')
    return value


def _device(value: Any) -> int:
    if type(value) is not int or value not in (1, 2, 3):
        raise ValueError('device_id must be 1, 2 or 3')
    return value


def _logit(p: float) -> float:
    p = min(1 - 1e-9, max(1e-9, p))
    return math.log(p / (1 - p))


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    e = math.exp(z)
    return e / (1 + e)


@dataclass(frozen=True)
class Evidence:
    source: str
    action: str
    device_id: int
    command_id: str
    confidence: float
    calibrated_confidence: float
    sqi: float
    effective_confidence: float
    strength: float
    stamp_ms: float
    event_ms: float
    received_ms: float
    intent_id: str | None
    final_for_intent: bool


@dataclass
class Group:
    device_id: int
    opened_ms: float
    lo: float
    hi: float
    intent_id: str | None
    # At most 2 modalities x 2 actions. Repeated frames never multiply evidence.
    candidates: dict[str, dict[str, Evidence]] = field(default_factory=dict)
    sealed: set[str] = field(default_factory=set)
    event_count: int = 0


class _SingleWindowArbitrator:
    """Calibrated, SQI-discounted log-odds with event-time watermarks.

    Each source contributes a signed log-odds (ON > 0, OFF < 0); contributions
    are summed with the prior into posterior P(ON). Agreeing sources therefore
    raise confidence, and a clearly stronger source wins a conflict.

    Contract: one caller, one monotonic clock, bounded lateness per modality.
    `final_for_intent=True` promises no further valid revisions from that source
    for the supplied intent_id. Safe early commit requires BOTH such seals.
    Identity calibration is a convenience, NOT evidence of statistical validity.
    """

    def __init__(
        self, window_ms: float = 300, priority: str | None = None,
        max_age_ms: float = 2000, *,
        latency_ms: Mapping[str, float] | None = None,
        lateness_ms: Mapping[str, float] | None = None,
        calibrators: Mapping[str, Callable[[float], float]] | None = None,
        source_weights: Mapping[str, float] | None = None,
        prior_on: float = 0.5, accept_threshold: float = 0.80,
        reject_threshold: float = 0.60, min_evidence_confidence: float = 0.60,
        conflict_margin_logodds: float = 0.60,
        source_margin_logodds: float = 0.15,
        recency_logodds_per_ms: float = 0.001,
        refractory_ms: float = 500, held_ttl_ms: float = 450, held_rearm_ms: float = 700,
        max_seen: int = 4096,
        max_closed_intents: int = 512, max_pending: int = 3,
        future_tolerance_ms: float = 1,
        id_generator: Callable[[], str] | None = None,
        initial_states: Mapping[int, str] | None = None,
        policy: str = 'fusion', priority_source: str = 'gesture',
        priority_fallback: bool = False,
        sources: tuple[str, ...] | list[str] = SOURCES,
        max_confidence: float = 0.99,
        voice_onset_wait_ms: float = 250, voice_busy_max_ms: float = 3000,
        utterance_max_ms: float = 2500, voice_state_ttl_ms: float = 1500,
    ) -> None:
        if priority is not None:
            raise ValueError("priority is removed: use policy='priority' with priority_source")
        if policy not in POLICIES:
            raise ValueError(f'policy must be one of {POLICIES}')
        if priority_source not in SOURCES:
            raise ValueError(f'priority_source must be one of {SOURCES}')
        if type(priority_fallback) is not bool:
            raise ValueError('priority_fallback must be bool')
        self.policy, self.priority_source = policy, priority_source
        # priority_fallback: when priority_source wins a conflict but its own
        # confidence is below accept_threshold, decide by fusion instead of
        # leaving the conflict AMBIGUOUS.
        self.priority_fallback = priority_fallback
        # Modalities actually running. A disabled modality is never waited for.
        if not sources or set(sources) - set(SOURCES):
            raise ValueError(f'sources must be a non-empty subset of {SOURCES}')
        self.sources = tuple(s for s in SOURCES if s in sources)
        # Recognizer scores saturate (Vosk with a closed grammar reports 1.000 for
        # most commands, i.e. ~20 log-odds); cap them so no single observation is
        # treated as certain.
        self.max_confidence = _number(max_confidence, 'max_confidence', .5, 1 - 1e-6)
        # Voice activity (event_kind 'voice_state' from voice.py), used to wait for
        # an utterance that overlaps a gesture and to skip waiting when voice is idle.
        # voice_onset_wait_ms: voice.py reports 'speaking' on the first active 100 ms
        # block, so an utterance starting at the very end of the window is seen
        # 100-200 ms later; 250 ms leaves one missed (too quiet) block of margin.
        self.voice_onset_wait_ms = _number(voice_onset_wait_ms, 'voice_onset_wait_ms', 0)
        self.voice_busy_max_ms = _number(voice_busy_max_ms, 'voice_busy_max_ms', 0)
        self.utterance_max_ms = _number(utterance_max_ms, 'utterance_max_ms', 0)
        self.voice_state_ttl_ms = _number(voice_state_ttl_ms, 'voice_state_ttl_ms', 1)
        self._voice_busy = False
        self._voice_busy_since = -math.inf
        self._voice_state_ms = -math.inf
        self.window_ms = _number(window_ms, 'window_ms', 1e-6)
        self.max_age_ms = _number(max_age_ms, 'max_age_ms', 1e-6)
        self.refractory_ms = _number(refractory_ms, 'refractory_ms', 0)
        self.held_ttl_ms = _number(held_ttl_ms, 'held_ttl_ms', 1)
        # gesture.py: release_ms 400 (hand absent) + hold_ms 300 (new dwell).
        self.held_rearm_ms = _number(held_rearm_ms, 'held_rearm_ms', 0)
        self._held: Evidence | None = None
        self._held_observed_ms = -math.inf
        self._held_expires_ms = -math.inf
        # One user action is evidence for one decision only. A held hand stays
        # usable until a decision on its device has used gesture evidence
        # (the gesture's own command, or the held state itself); after that the
        # same hold is consumed and cannot vote again (no double counting).
        self._held_since_ms = -math.inf
        self._gesture_used_ms: dict[int, float] = {}
        self._held_last_key: tuple[int, str] | None = None
        self._held_released_ms = -math.inf
        self.future_tolerance_ms = _number(future_tolerance_ms, 'future_tolerance_ms', 0)
        self.prior_on = _number(prior_on, 'prior_on', 1e-6, 1 - 1e-6)
        self.accept_threshold = _number(accept_threshold, 'accept_threshold', .5, 1)
        self.reject_threshold = _number(reject_threshold, 'reject_threshold', .5, 1)
        if self.reject_threshold >= self.accept_threshold:
            raise ValueError('reject_threshold must be less than accept_threshold')
        self.min_evidence = _number(min_evidence_confidence, 'min_evidence_confidence', .500001, 1)
        self.conflict_margin = _number(conflict_margin_logodds, 'conflict_margin_logodds', 0)
        self.source_margin = _number(source_margin_logodds, 'source_margin_logodds', 0)
        self.recency_rate = _number(recency_logodds_per_ms, 'recency_logodds_per_ms', 0)
        for name, value, low, high in (
            ('max_seen', max_seen, 1, 1_000_000),
            ('max_closed_intents', max_closed_intents, 1, 1_000_000),
            ('max_pending', max_pending, 1, 3),
        ):
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f'invalid {name}')
        self.max_seen, self.max_closed_intents, self.max_pending = max_seen, max_closed_intents, max_pending
        self.latency = self._source_config(latency_ms, {'voice': 700, 'gesture': 300}, 'latency_ms', math.inf)
        self.lateness = self._source_config(lateness_ms, {'voice': 1200, 'gesture': 600}, 'lateness_ms', math.inf)
        self.weights = self._source_config(source_weights, {'voice': 1, 'gesture': 1}, 'source_weights', 1)
        if any(self.lateness[s] < self.latency[s] for s in SOURCES):
            raise ValueError('lateness bounds must cover compensated recognition latency')
        self.calibrators: dict[str, Callable[[float], float]] = {s: float for s in SOURCES}
        if calibrators:
            if set(calibrators) - set(SOURCES) or not all(callable(f) for f in calibrators.values()):
                raise ValueError('invalid calibrators')
            self.calibrators.update(calibrators)
        sequence = count(1)
        self._new_id = id_generator or (lambda: f'arb-{next(sequence):08d}')
        self._pending: dict[int, Group] = {}
        self._seen: OrderedDict[tuple[str, str], None] = OrderedDict()
        self._closed_intents: OrderedDict[tuple[int, str], None] = OrderedDict()
        self._closed_until: dict[int, float] = {}
        self._cooldown: dict[int, float] = {}
        self._cooldown_actions: dict[int, frozenset[str]] = {}
        self._states: dict[int, str | None] = {d: None for d in (1, 2, 3)}
        self._inflight: dict[int, tuple[str, str]] = {}
        for d, action in (initial_states or {}).items():
            self.set_device_state(d, action)
        self._last_time = -math.inf

    @staticmethod
    def _source_config(values: Mapping[str, float] | None, defaults: dict[str, float],
                       name: str, upper: float) -> dict[str, float]:
        result = dict(defaults)
        if values:
            if set(values) - set(SOURCES):
                raise ValueError(f'invalid source in {name}')
            result.update(values)
        return {s: _number(v, name, 0, upper) for s, v in result.items()}

    def _start_refractory(self, device: int, until: float, actions) -> None:
        self._cooldown[device] = until
        self._cooldown_actions[device] = frozenset(actions)

    def _in_refractory(self, e: Evidence, now: float) -> bool:
        """Within refractory_ms of a decision, drop only repeats of an action that
        decision already covered (echo, re-trigger). A different action is a new
        instruction and is never dropped silently; its group still commits only
        after the refractory interval (see Arbitrator._deadline)."""
        return (now < self._cooldown.get(e.device_id, -math.inf)
                and e.action in self._cooldown_actions.get(e.device_id, ()))

    def _validate_clock(self, now: float) -> float:
        now = _number(now, 'now')
        if now < self._last_time:
            raise ValueError('clock moved backwards')
        return now

    def _validate(self, event: Mapping[str, Any], now: float) -> Evidence:
        if not isinstance(event, Mapping):
            raise ValueError('event must be a mapping')
        s, action = event.get('source'), event.get('action')
        if s not in SOURCES or action not in ACTIONS:
            raise ValueError('invalid source or action')
        device = _device(event.get('device_id'))
        key = _identifier(event.get('command_id'), 'command_id')
        confidence = _number(event.get('confidence'), 'confidence', 0, 1)
        name = 'confirmed_monotonic_ms' if s == 'gesture' else 'recognized_monotonic_ms'
        stamp = _number(event.get(name), name)
        if stamp > now + self.future_tolerance_ms or now - stamp > self.max_age_ms:
            raise ValueError('stale event or incompatible clock')
        intent = event.get('intent_id')
        if intent is not None:
            intent = _identifier(intent, 'intent_id')
        final = event.get('final_for_intent', False)
        if type(final) is not bool or (final and intent is None):
            raise ValueError('a final seal requires a nonempty intent_id')
        sqi = _number(event.get('sqi', 1), 'sqi', 0, 1)
        calibrated = _number(self.calibrators[s](confidence), 'calibrated confidence', 0, 1)
        calibrated = min(calibrated, self.max_confidence)
        # Scores below chance abstain; they are not inverted into opposite commands.
        q = 0.5 + sqi * max(0, calibrated - 0.5)
        strength = self.weights[s] * _logit(q)
        return Evidence(s, action, device, key, confidence, calibrated, sqi, q,
                        strength, stamp, self._event_time(s, event, stamp), now, intent, final)

    def _event_time(self, source: str, event: Mapping[str, Any], stamp: float) -> float:
        """When the user started the command, on the shared host clock.

        Both modalities are aligned on the START of the action, so a gesture
        and an utterance begun together fall into the same window:
          voice:   utterance_start_monotonic_ms (start of the last speech burst)
          gesture: capture_monotonic_ms - stable_hold_ms (pose became stable)
        Without these fields (older recognizers, tests) the fixed latency
        offset is used: stamp - latency_ms[source]."""
        if source == 'voice' and event.get('utterance_start_monotonic_ms') is not None:
            start = _number(event['utterance_start_monotonic_ms'], 'utterance_start_monotonic_ms',
                            upper=stamp)
            # Continuous noise can start a burst seconds before the command; keep
            # the start inside the voice lateness bound so the command is not
            # discarded as late (200 ms margin for pipe/loop delay).
            return max(start, stamp - max(self.latency['voice'], self.lateness['voice'] - 200))
        if (source == 'gesture' and event.get('capture_monotonic_ms') is not None
                and event.get('stable_hold_ms') is not None):
            capture = _number(event['capture_monotonic_ms'], 'capture_monotonic_ms',
                              upper=stamp + self.future_tolerance_ms)
            hold = _number(event['stable_hold_ms'], 'stable_hold_ms', 0, self.max_age_ms)
            return capture - hold
        return stamp - self.latency[source]

    def update_gesture_state(self, event: Mapping[str, Any], now: float) -> str:
        """Update a held-hand observation, never create an actuator command."""
        now = self._validate_clock(now)
        if not isinstance(event, Mapping) or event.get('source') != 'gesture':
            raise ValueError('gesture state must come from gesture source')
        if event.get('event_kind') != 'gesture_state' or type(event.get('active')) is not bool:
            raise ValueError('invalid gesture state envelope')
        observed = _number(event.get('observed_monotonic_ms'), 'observed_monotonic_ms')
        if observed > now + self.future_tolerance_ms:
            raise ValueError('gesture state clock is in the future')
        e = self._validate(event, now) if event['active'] else None
        self._last_time = now
        if observed <= self._held_observed_ms:
            return 'out_of_order_state'
        if now - observed >= self.held_ttl_ms:
            return 'expired_state'
        if e is None:
            self._end_hold(observed)
            self._held_observed_ms = observed
            self._held = None
            self._held_expires_ms = -math.inf
            return 'cleared'
        previous = self._held
        key = (e.device_id, e.action)
        if previous is not None and now >= self._held_expires_ms:
            self._end_hold(self._held_observed_ms)   # heartbeats stopped: hold ended
            previous = None
        continuing = previous is not None and (previous.device_id, previous.action) == key
        # A score dip makes gesture.py clear and re-raise the same hold while the
        # hand never moved (log 26/11: 6 of 62 holds, gaps 332-515 ms). Like
        # gesture.py's own latch, only a gap of >= held_rearm_ms is a new hold.
        flicker = (previous is None and key == self._held_last_key
                   and observed - self._held_released_ms < self.held_rearm_ms)
        if not (continuing or flicker):
            self._held_since_ms = observed  # a new hold begins
        self._held_observed_ms = observed
        self._held = e
        self._held_expires_ms = observed + self.held_ttl_ms
        return 'refreshed'

    def update_voice_state(self, event: Mapping[str, Any], now: float) -> str:
        """Voice activity from voice.py: speaking=True while an utterance is in
        progress (until its FINAL is emitted), False when idle. Never a command."""
        now = self._validate_clock(now)
        if not isinstance(event, Mapping) or event.get('source') != 'voice':
            raise ValueError('voice state must come from voice source')
        if event.get('event_kind') != 'voice_state' or type(event.get('speaking')) is not bool:
            raise ValueError('invalid voice state envelope')
        observed = _number(event.get('observed_monotonic_ms'), 'observed_monotonic_ms')
        if observed > now + self.future_tolerance_ms:
            raise ValueError('voice state clock is in the future')
        start = event.get('utterance_start_monotonic_ms')
        if event['speaking']:
            start = observed if start is None else _number(
                start, 'utterance_start_monotonic_ms', upper=observed + self.future_tolerance_ms)
        self._last_time = now
        if observed <= self._voice_state_ms:
            return 'out_of_order_state'
        self._voice_state_ms = observed
        changed = event['speaking'] != self._voice_busy or (
            event['speaking'] and start != self._voice_busy_since)
        self._voice_busy = event['speaking']
        self._voice_busy_since = start if event['speaking'] else -math.inf
        return 'changed' if changed else 'refreshed'

    def _voice_state_known(self) -> bool:
        return self._last_time - self._voice_state_ms <= self.voice_state_ttl_ms

    def _voice_overlaps(self, group: Group) -> bool:
        """An utterance in progress that may belong to this group's window."""
        return (self._voice_busy
                and group.lo - self.utterance_max_ms <= self._voice_busy_since
                <= group.hi + self.window_ms)

    def _end_hold(self, at_ms: float) -> None:
        if self._held is not None:
            self._held_last_key = (self._held.device_id, self._held.action)
            self._held_released_ms = at_ms

    def _held_for(self, device_id: int, now: float) -> Evidence | None:
        """The held gesture for this device, unless expired or already consumed."""
        if (self._held is not None and now < self._held_expires_ms
                and self._held.device_id == device_id
                and self._held_since_ms > self._gesture_used_ms.get(device_id, -math.inf)):
            return self._held
        return None

    def clear_gesture_state(self) -> None:
        """Clear on recognizer disconnect/shutdown; keep the reorder watermark."""
        self._end_hold(self._held_observed_ms)
        self._held = None
        self._held_expires_ms = -math.inf

    def _deadline(self, group: Group) -> float:
        """When no running modality can still add evidence to this group."""
        unsealed = [s for s in self.sources if s not in group.sealed]
        if not unsealed:
            return max(e.received_ms for slots in group.candidates.values() for e in slots.values())
        return max(self._source_ready_ms(group, s) for s in unsealed)

    def _source_ready_ms(self, group: Group, source: str) -> float:
        window_end = group.lo + self.window_ms
        if source == 'gesture' and 'gesture' in group.candidates:
            # A gesture command needs its pose stable for hold_ms (300 ms) with
            # >= 70% of frames, so no other gesture can START inside this
            # window: nothing can revise it, no need to wait any longer.
            return window_end
        if source == 'voice' and self._voice_state_known():
            if self._voice_overlaps(group):
                # Speaking now: wait for that utterance's FINAL, but never forever.
                return group.opened_ms + self.voice_busy_max_ms
            # Idle (or speaking about something later): only allow a speech onset
            # inside the window to be detected.
            return window_end + self.voice_onset_wait_ms
        # Bounded lateness: an action started inside the window arrives by then.
        return window_end + self.lateness[source]

    @property
    def next_deadline_ms(self) -> float | None:
        """Absolute monotonic deadline; None means no timer is needed."""
        return min((self._deadline(g) for g in self._pending.values()), default=None)

    @property
    def memory_usage(self) -> dict[str, int]:
        return dict(pending=len(self._pending), seen=len(self._seen),
                    closed_intents=len(self._closed_intents),
                    candidates=sum(len(a) for g in self._pending.values() for a in g.candidates.values()),
                    held_states=int(self._held is not None))

    @staticmethod
    def _remember(cache: OrderedDict, key: Any, limit: int) -> None:
        cache[key] = None
        if len(cache) > limit:
            cache.popitem(last=False)

    def submit(self, event: Mapping[str, Any], now: float) -> tuple[list[dict[str, Any]], str]:
        """Return (terminal decisions, input disposition); invalid input is atomic."""
        now = self._validate_clock(now)
        e = self._validate(event, now)  # No clock/cache/state mutation before this succeeds.
        self._last_time = now
        outputs = self.flush(now)
        key = (e.source, e.command_id)
        if key in self._seen:
            return outputs, 'duplicate'
        self._remember(self._seen, key, self.max_seen)
        d = e.device_id
        if e.intent_id is not None and (d, e.intent_id) in self._closed_intents:
            return outputs, 'closed_intent'
        if e.event_ms < self._closed_until.get(d, -math.inf):
            return outputs, 'late_closed_window'
        if self._in_refractory(e, now):
            return outputs, 'refractory'
        # This is a protocol lateness bound, not a probabilistic latency estimate.
        if now - e.event_ms > self.lateness[e.source]:
            return outputs, 'late_beyond_bound'
        g = self._pending.get(d)
        if g is not None:
            if e.intent_id != g.intent_id:
                return outputs, 'busy_other_intent'
            if max(g.hi, e.event_ms) - min(g.lo, e.event_ms) >= self.window_ms:
                return outputs, 'outside_active_window'
            if e.source in g.sealed:
                return outputs, 'source_sealed'
        else:
            if len(self._pending) >= self.max_pending:
                return outputs, 'pending_capacity'
            g = Group(d, now, e.event_ms, e.event_ms, e.intent_id)
            self._pending[d] = g
        g.lo, g.hi = min(g.lo, e.event_ms), max(g.hi, e.event_ms)
        g.event_count += 1
        slots = g.candidates.setdefault(e.source, {})
        if e.final_for_intent:
            # A trusted final revision supersedes provisional observations.
            g.candidates[e.source] = {e.action: e}
            g.sealed.add(e.source)
        else:
            previous = slots.get(e.action)
            if previous is None or self._better(e, previous):
                slots[e.action] = e
        # Deadline may shrink after a seal. No clock advance or sleep is necessary.
        if self._deadline(g) <= now:
            outputs.append(self._commit(g, now))
        return outputs, 'buffered'

    def _better(self, new: Evidence, old: Evidence) -> bool:
        # Equivalent to comparing strength + rate*event_ms, using a local delta
        # to avoid loss of precision with large monotonic-clock origins.
        delta = new.strength - old.strength + self.recency_rate * (new.event_ms - old.event_ms)
        if delta != 0:
            return delta > 0
        return (new.event_ms, new.command_id) > (old.event_ms, old.command_id)

    def _source_evidence(self, group: Group, source: str, held: Evidence | None = None) -> dict[str, Any]:
        if source == 'gesture' and held is not None:
            return dict(source=source, signed_logodds=held.strength if held.action == 'ON' else -held.strength,
                        internal_ambiguous=False, selected_command_id=held.command_id,
                        persistent_state=True, expires_ms=self._held_expires_ms,
                        candidates=[asdict(held)])
        slots = group.candidates.get(source, {})
        ranked = sorted(slots.values(), key=lambda e: e.action)
        utilities = {e.action: max(0, e.strength - self.recency_rate * (group.hi - e.event_ms)) for e in ranked}
        on, off = utilities.get('ON', 0), utilities.get('OFF', 0)
        difference = on - off
        internal_tie = len(slots) == 2 and abs(difference) <= self.source_margin
        if internal_tie:
            difference = 0.0
        chosen = slots.get('ON' if difference > 0 else 'OFF') if difference else None
        return dict(source=source, signed_logodds=difference,
                    internal_ambiguous=internal_tie,
                    selected_command_id=chosen.command_id if chosen else None,
                    candidates=[asdict(e) for e in ranked])

    def _commit(self, group: Group, now: float) -> dict[str, Any]:
        # The held hand stands in for a gesture only when the group has none: a
        # gesture command in the group is judged on its own score, not on a later
        # heartbeat of the same hold.
        held = None if 'gesture' in group.candidates else self._held_for(group.device_id, now)
        details = [self._source_evidence(group, s, held) for s in SOURCES
                   if s in group.candidates or (s == 'gesture' and held is not None)]
        # Log-odds fusion: each source adds its signed evidence (ON > 0).
        evidence = sum(item['signed_logodds'] for item in details)
        support = {action: [item for item in details
                            if item['signed_logodds'] * (1 if action == 'ON' else -1) > 0]
                   for action in ACTIONS}
        conflict = bool(support['ON'] and support['OFF'])
        posterior_on = _sigmoid(_logit(self.prior_on) + evidence)
        suggested = 'ON' if posterior_on > .5 else 'OFF' if posterior_on < .5 else None
        confidence = max(posterior_on, 1 - posterior_on)
        # Strongest single observation behind the suggested action.
        strongest = max((c['effective_confidence'] for item in support.get(suggested, [])
                         for c in item['candidates'] if c['action'] == suggested), default=0.)
        internal = any(item['internal_ambiguous'] for item in details)
        rule = (self._priority_rule(details)
                if self.policy == 'priority' and conflict and not internal else None)
        if rule is not None and self.priority_fallback and rule[1] < self.accept_threshold:
            rule = None  # priority source too unsure to act: let fusion decide
        if rule is not None:
            # Voice and gesture disagree: follow priority_source, judged on its
            # own evidence. The rule picks the action; it never lowers the bar.
            suggested, confidence = rule
            if confidence < self.reject_threshold:
                outcome, reason = 'REJECT', 'priority_below_reject_threshold'
            elif confidence < self.accept_threshold:
                outcome, reason = 'AMBIGUOUS', 'priority_below_accept_threshold'
            else:
                outcome, reason = 'ACCEPT', f'priority_{self.priority_source}'
        elif internal:
            outcome, reason = 'AMBIGUOUS', 'within_source_conflict'
        elif not support['ON'] and not support['OFF']:
            outcome, reason = 'REJECT', 'no_usable_evidence'
        elif conflict and abs(evidence) < self.conflict_margin:
            outcome, reason = 'AMBIGUOUS', 'conflicting_evidence'
        elif suggested is None or not support[suggested]:
            # The prior alone must never choose an action nobody asked for.
            outcome, reason = 'AMBIGUOUS', 'prior_without_support'
        elif strongest < self.min_evidence:
            outcome, reason = 'REJECT', 'weak_evidence'
        elif confidence < self.reject_threshold:
            outcome, reason = 'REJECT', 'below_reject_threshold'
        elif confidence < self.accept_threshold:
            outcome, reason = 'AMBIGUOUS', 'below_accept_threshold'
        else:
            outcome, reason = 'ACCEPT', 'conflict_resolved' if conflict else 'evidence_accepted'
        action = suggested if outcome == 'ACCEPT' else None
        known = self._states[group.device_id]
        actuate = outcome == 'ACCEPT' and action != known
        output_id = _identifier(self._new_id(), 'output_id')
        return self._finish(group, now, held, details, posterior_on, evidence, conflict,
                            confidence, outcome, reason, suggested, action, known,
                            actuate, output_id, rule_applied=rule is not None)

    def _priority_rule(self, details: list[dict[str, Any]]) -> tuple[str, float] | None:
        """(action, confidence) of priority_source, or None if it cannot rule
        (absent, or its evidence is weaker than min_evidence_confidence)."""
        first = next((item for item in details if item['source'] == self.priority_source), None)
        if first is None or not first['signed_logodds']:
            return None
        action = 'ON' if first['signed_logodds'] > 0 else 'OFF'
        strongest = max((c['effective_confidence'] for c in first['candidates']
                         if c['action'] == action), default=0.)
        if strongest < self.min_evidence:
            return None
        p_on = _sigmoid(_logit(self.prior_on) + first['signed_logodds'])
        return action, (p_on if action == 'ON' else 1 - p_on)

    def _finish(self, group, now, held, details, posterior_on, evidence, conflict,
                confidence, outcome, reason, suggested, action, known, actuate, output_id,
                rule_applied=False):
        origin_input_ids = [e.command_id for slots in group.candidates.values() for e in slots.values()]
        retained = [e for source, slots in group.candidates.items() for e in slots.values()
                    if not (source == 'gesture' and held is not None)]
        if held is not None:
            retained.append(held)
        retained.sort(key=lambda e: (e.source, e.action, e.event_ms, e.command_id))
        out = dict(output_id=output_id, outcome=outcome, device_id=group.device_id,
                   action=action, suggested_action=suggested, actuate=actuate,
                   confidence=confidence, posterior_on=posterior_on, evidence_logodds=evidence,
                   conflict=conflict, score_kind='posterior_identity_calibration', reason=reason,
                   intent_id=group.intent_id, input_ids=[e.command_id for e in retained],
                   origin_input_ids=origin_input_ids,
                   event_count=group.event_count, evidence=details,
                   received_ms=group.opened_ms, event_start_ms=group.lo,
                   event_end_ms=group.lo+self.window_ms, deadline_ms=self._deadline(group),
                   decided_ms=now, arbitration_wait_ms=now-group.opened_ms,
                   early_commit=len(group.sealed) == 2,
                   known_state=known, no_op=outcome == 'ACCEPT' and not actuate,
                   held_gesture_used=held is not None, policy=self.policy,
                   priority_source=self.priority_source if self.policy == 'priority' else None,
                   priority_rule_applied=rule_applied)
        if 'gesture' in group.candidates or held is not None:
            self._gesture_used_ms[group.device_id] = now  # consumes the current hold
        if actuate:
            self._states[group.device_id] = None
            self._inflight[group.device_id] = (output_id, action)
        self._closed_until[group.device_id] = max(self._closed_until.get(group.device_id, -math.inf), group.lo+self.window_ms)
        covered = [a for slots in group.candidates.values() for a in slots]
        self._start_refractory(group.device_id, now + self.refractory_ms,
                               covered + ([held.action] if held is not None else []))
        if group.intent_id is not None:
            self._remember(self._closed_intents, (group.device_id, group.intent_id), self.max_closed_intents)
        del self._pending[group.device_id]
        return out

    def flush(self, now: float) -> list[dict[str, Any]]:
        """Commit all due groups in deterministic (deadline, device) order."""
        now = self._validate_clock(now)
        self._last_time = now
        if self._held is not None and now >= self._held_expires_ms:
            self.clear_gesture_state()
        due = sorted((g for g in self._pending.values() if self._deadline(g) <= now),
                     key=lambda g: (self._deadline(g), g.device_id))
        return [self._commit(g, now) for g in due]

    def cancel_pending(self) -> dict[int, dict[str, Any]]:
        """Cancel without actuation; caller should log the returned groups."""
        cancelled = {d: dict(opened=g.opened_ms, events=[asdict(e) for slots in g.candidates.values() for e in slots.values()])
                     for d, g in self._pending.items()}
        # Cancellation also tombstones these event windows; delayed packets cannot reopen them.
        for d, g in self._pending.items():
            self._closed_until[d] = max(self._closed_until.get(d, -math.inf), g.lo+self.window_ms)
            self._start_refractory(d, self._last_time + self.refractory_ms,
                                   [a for slots in g.candidates.values() for a in slots])
            if g.intent_id is not None:
                self._remember(self._closed_intents, (d, g.intent_id), self.max_closed_intents)
        self._pending.clear()
        self.clear_gesture_state()
        return cancelled

    def set_device_state(self, device_id: int, action: str) -> None:
        """Synchronize an authoritative external state; supersedes in-flight tracking."""
        d = _device(device_id)
        if action not in ACTIONS:
            raise ValueError('invalid action')
        self._states[d] = action
        self._inflight.pop(d, None)

    def acknowledge(self, device_id: int, output_id: str, success: bool) -> bool:
        """Apply an ACK only for the current output; stale ACKs are ignored."""
        d = _device(device_id)
        if type(success) is not bool:
            raise ValueError('success must be bool')
        pending = self._inflight.get(d)
        if pending is None or pending[0] != output_id:
            return False
        self._states[d] = pending[1] if success else None
        del self._inflight[d]
        return True


class Arbitrator(_SingleWindowArbitrator):
    """Bounded event-time groups per device; outside-window events are queued.

    The earliest group per device commits first, even if a later group is sealed.
    A queued group waits until the refractory interval of the previous decision
    on its device has passed, so two decisions are never closer than
    refractory_ms. One explicit intent never yields more than one group.
    Evidence, fusion, ACK and ID semantics remain those of the existing core.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._groups = {}
        self.max_groups_per_device = 8

    def _deadline(self, group):
        return max(super()._deadline(group), self._cooldown.get(group.device_id, -math.inf))

    def _first_come(self, e, now):
        """Baseline (policy='fcfs', 'Use First'): no grouping, waiting, fusion,
        thresholds or refractory. Every recognized command is decided at once,
        in arrival order; recognizer-side thresholds still apply."""
        d = e.device_id
        known = self._states[d]
        actuate = e.action != known
        output_id = _identifier(self._new_id(), 'output_id')
        if actuate:
            self._states[d] = None
            self._inflight[d] = (output_id, e.action)
        return dict(output_id=output_id, outcome='ACCEPT', device_id=d, action=e.action,
                    suggested_action=e.action, actuate=actuate,
                    confidence=e.effective_confidence, posterior_on=None, evidence_logodds=None,
                    conflict=False, score_kind='recognizer_confidence', reason='fcfs_first_come',
                    intent_id=e.intent_id, input_ids=[e.command_id], origin_input_ids=[e.command_id],
                    event_count=1, evidence=[dict(source=e.source, candidates=[asdict(e)])],
                    received_ms=now, event_start_ms=e.event_ms, event_end_ms=e.event_ms,
                    deadline_ms=now, decided_ms=now, arbitration_wait_ms=0.0,
                    early_commit=False, known_state=known, no_op=not actuate,
                    held_gesture_used=False, policy='fcfs', priority_source=None,
                    priority_rule_applied=False)

    def _sync_heads(self):
        self._pending = {d: groups[0] for d, groups in self._groups.items() if groups}

    @property
    def next_deadline_ms(self):
        return min((self._deadline(g[0]) for g in self._groups.values() if g), default=None)

    @property
    def memory_usage(self):
        return dict(pending=sum(len(g) for g in self._groups.values()),
                    pending_devices=len(self._groups), seen=len(self._seen),
                    closed_intents=len(self._closed_intents),
                    candidates=sum(len(slots) for groups in self._groups.values()
                                   for g in groups for slots in g.candidates.values()),
                    held_states=int(self._held is not None))

    def submit(self, event, now):
        now = self._validate_clock(now)
        e = self._validate(event, now)
        self._last_time = now
        outputs = self.flush(now)
        key = (e.source, e.command_id)
        if key in self._seen:
            return outputs, 'duplicate'
        self._remember(self._seen, key, self.max_seen)
        if self.policy == 'fcfs':
            outputs.append(self._first_come(e, now))
            return outputs, 'decided'
        d = e.device_id
        if e.intent_id is not None and (d,e.intent_id) in self._closed_intents:
            return outputs, 'closed_intent'
        if e.event_ms < self._closed_until.get(d,-math.inf):
            return outputs, 'late_closed_window'
        if self._in_refractory(e, now):
            return outputs, 'refractory'
        if now-e.event_ms > self.lateness[e.source]:
            return outputs, 'late_beyond_bound'
        groups = self._groups.get(d, [])
        compatible = [g for g in groups if e.intent_id == g.intent_id
                      and max(g.hi,e.event_ms)-min(g.lo,e.event_ms)<self.window_ms]
        if compatible:
            g = min(compatible,key=lambda g:g.lo)
            if e.source in g.sealed:
                return outputs, 'source_sealed'
        elif e.intent_id is not None and any(g.intent_id == e.intent_id for g in groups):
            # Same explicit intent but outside its window: do not split it in two.
            return outputs, 'outside_active_window'
        else:
            if d not in self._groups and len(self._groups)>=self.max_pending:
                return outputs, 'pending_capacity'
            if len(groups)>=self.max_groups_per_device:
                return outputs, 'pending_group_capacity'
            # Different explicit intents are isolated, not fused.
            g = Group(d,now,e.event_ms,e.event_ms,e.intent_id)
            groups.append(g)
            self._groups[d] = groups
        g.lo,g.hi = min(g.lo,e.event_ms),max(g.hi,e.event_ms)
        g.event_count += 1
        slots = g.candidates.setdefault(e.source,{})
        if e.final_for_intent:
            g.candidates[e.source] = {e.action:e}
            g.sealed.add(e.source)
        else:
            previous = slots.get(e.action)
            if previous is None or self._better(e,previous):
                slots[e.action] = e
        groups.sort(key=lambda item:item.lo)
        self._sync_heads()
        outputs.extend(self.flush(now))
        return outputs,'buffered'

    def flush(self, now):
        now = self._validate_clock(now)
        self._last_time = now
        if self._held is not None and now>=self._held_expires_ms:
            self.clear_gesture_state()
        result=[]
        while True:
            self._sync_heads()
            due=[g for g in self._pending.values() if self._deadline(g)<=now]
            if not due:
                break
            group=min(due,key=lambda g:(self._deadline(g),g.device_id))
            result.append(self._commit(group,now))
            groups=self._groups[group.device_id]
            groups.remove(group)
            if not groups:
                del self._groups[group.device_id]
        self._sync_heads()
        return result

    def cancel_pending(self):
        cancelled={}
        for d,groups in self._groups.items():
            cancelled[d]=dict(opened=min(g.opened_ms for g in groups),
                             events=[asdict(e) for g in groups for slots in g.candidates.values() for e in slots.values()])
            for g in groups:
                self._closed_until[d]=max(self._closed_until.get(d,-math.inf),g.lo+self.window_ms)
                if g.intent_id is not None:
                    self._remember(self._closed_intents,(d,g.intent_id),self.max_closed_intents)
            self._start_refractory(d, self._last_time + self.refractory_ms,
                                   [a for g in groups for slots in g.candidates.values() for a in slots])
        self._groups.clear()
        self._pending.clear()
        self.clear_gesture_state()
        return cancelled
