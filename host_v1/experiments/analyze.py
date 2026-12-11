"""Analyze labeled trials from main.py (protocol v3).

NONE / misses count as FN for the six command classes. Latency is broken down
into recognition, arbitration, host queue, HTTP and gateway CoAP stages without
ever subtracting timestamps across Windows and VM clocks.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from common import LABELS, is_confirmed_result, label, percentiles, read_jsonl, write_csv


def classification(truth: list[str], prediction: list[str]) -> dict[str, Any]:
    classes = list(LABELS) + ['NONE']
    matrix = {t: {p: 0 for p in classes} for t in classes}
    for t, p in zip(truth, prediction):
        matrix[t][p] += 1
    per_class = []
    for c in LABELS:
        tp = matrix[c][c]
        fn = sum(matrix[c].values()) - tp
        fp = sum(matrix[t][c] for t in classes if t != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        per_class.append(dict(label=c, support=tp + fn, tp=tp, fp=fp, fn=fn,
                              precision=round(prec, 4), recall=round(rec, 4), f1=round(f1, 4)))
    cmd_idx = [i for i, t in enumerate(truth) if t != 'NONE']
    correct = sum(truth[i] == prediction[i] for i in cmd_idx)
    return dict(
        command_trials=len(cmd_idx),
        command_accuracy=round(correct / len(cmd_idx), 4) if cmd_idx else None,
        macro_f1=round(sum(x['f1'] for x in per_class) / len(LABELS), 4),
        none_trials=sum(t == 'NONE' for t in truth),
        matrix=matrix,
        per_class=per_class,
    )


def _recognition_latency_ms(ev: dict[str, Any]) -> tuple[float | None, float | None]:
    """Return (primary_recognition_ms, full_action_to_emit_ms) for one input event.

    Gesture: primary = confirmed_monotonic_ms - (capture_monotonic_ms - stable_hold_ms)
             (stable dwell + MediaPipe callback + gate confirm).
    Voice:   primary = endpoint_delay_ms (speech end -> Vosk FINAL),
             full    = recognized_monotonic_ms - utterance_start_monotonic_ms.
    """
    src = ev.get('source')
    if src == 'gesture':
        cap, hold, conf = (ev.get('capture_monotonic_ms'),
                           ev.get('stable_hold_ms'),
                           ev.get('confirmed_monotonic_ms'))
        if cap is not None and hold is not None and conf is not None:
            span = float(conf) - (float(cap) - float(hold))
            return span, span
        cb = ev.get('frame_to_callback_ms')
        if cb is not None and hold is not None:
            span = float(hold) + float(cb)
            return span, span
        return None, None
    if src == 'voice':
        ep = ev.get('endpoint_delay_ms')
        rec = ev.get('recognized_monotonic_ms')
        ustart = ev.get('utterance_start_monotonic_ms', ev.get('speech_start_monotonic_ms'))
        full = (float(rec) - float(ustart)) if (rec is not None and ustart is not None) else None
        primary = float(ep) if ep is not None else full
        return primary, full
    return None, None


def emission_link(decision: dict[str, Any], inputs: list[dict[str, Any]],
                  events: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    """Resolve originating input events; never substitute a heartbeat timestamp."""
    ids = decision.get('origin_input_ids')
    method = 'origin_input_ids'
    if ids is None:
        ids = decision.get('input_ids', [])
        method = 'input_ids'
    evidence = [e for e in inputs if e['event'].get('command_id') in ids]
    if evidence:
        return evidence, method
    if decision.get('origin_input_ids') is not None or not decision.get('held_gesture_used'):
        return [], 'unresolved'
    selected = set(decision.get('input_ids', []))
    held = [e for e in events if e.get('kind') == 'held_state'
            and e.get('event', {}).get('command_id') in selected
            and e['event'].get('active') is True
            and e.get('received_ms', float('inf')) <= decision['decided_ms']]
    if len(held) != 1:
        return [], 'unresolved'
    state = held[0]['event']
    if state.get('device_id') != decision['device_id'] or state.get('action') != decision['action']:
        return [], 'unresolved'
    candidates = [e for e in inputs if e.get('status', 'buffered') == 'buffered'
                  and e.get('received_ms') == decision.get('received_ms')
                  and e['event'].get('source') == 'gesture'
                  and e['event'].get('device_id') == state.get('device_id')
                  and e['event'].get('action') == state.get('action')]
    return (candidates, 'reconstructed_group_opening') if len(candidates) == 1 else ([], 'unresolved')


def analyze(trials: list[dict[str, Any]], events: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    raw_trials = list(trials)
    valid = sorted([t for t in raw_trials if t.get('valid', True)], key=lambda t: t['start_ms'])
    if any(a['end_ms'] > b['start_ms'] for a, b in zip(valid, valid[1:])):
        raise ValueError('Overlapping trial windows')

    sent = {e['command_id']: e for e in events if e.get('kind') == 'network_sent'}
    results = {e['command_id']: e for e in events if e.get('kind') == 'network_result'}
    superseded = [e for e in events if e.get('kind') == 'network_superseded']
    if not sent:
        sent = {cid: e for cid, e in results.items() if e.get('sent_ms') is not None}

    def confirmed(r: dict[str, Any]) -> bool:
        return (r.get('transport_status') == 'executed'
                and is_confirmed_result(r.get('response'), r.get('command_id', ''), r.get('action', '')))

    http_ms, coap_ms, queue_ms, retx = [], [], [], []
    status_counts: Counter[str] = Counter()
    for cid, s in sent.items():
        r = results.get(cid)
        if not r:
            status_counts['missing_result'] += 1
            continue
        status_counts[r.get('transport_status', 'unknown')] += 1
        resp = r.get('response') or {}
        if resp.get('retransmissions') is not None:
            retx.append(int(resp['retransmissions']))
        if confirmed(r):
            http_ms.append(r['completed_ms'] - s['sent_ms'])
            if s.get('queued_ms') is not None:
                queue_ms.append(s['sent_ms'] - s['queued_ms'])
            if resp.get('coap_elapsed_ms') is not None:
                coap_ms.append(float(resp['coap_elapsed_ms']))
    for r in results.values():
        if r.get('transport_status') == 'expired_before_send':
            status_counts['expired_before_send'] += 1

    details, truth, recognized, accepted = [], [], [], []
    recog_ms, action_to_emit_ms, waits, cue_ack, emit_ack = [], [], [], [], []
    linkage = {'origin_input_ids': 0, 'input_ids': 0, 'reconstructed_group_opening': 0, 'unresolved': 0}

    for t in valid:
        begin, end = t['start_ms'], t['end_ms']
        inputs = sorted([e for e in events if e.get('kind') == 'input' and begin <= e.get('received_ms', -1) < end],
                        key=lambda e: e['received_ms'])
        decisions = sorted([e for e in events if e.get('kind') == 'decision' and begin <= e.get('received_ms', -1) < end],
                           key=lambda e: e['decided_ms'])
        accepts = [e for e in decisions if e['outcome'] == 'ACCEPT']
        rec = label(inputs[0]['event']['device_id'], inputs[0]['event']['action']) if inputs else 'NONE'
        acc = label(accepts[0]['device_id'], accepts[0]['action']) if accepts else 'NONE'
        truth.append(t['expected'])
        recognized.append(rec)
        accepted.append(acc)

        trial_recog = None
        if inputs and t['expected'] != 'NONE':
            primary, full = _recognition_latency_ms(inputs[0]['event'])
            if primary is not None:
                recog_ms.append(primary)
                trial_recog = round(primary, 3)
            if full is not None:
                action_to_emit_ms.append(full)

        completed, trial_links = [], []
        for decision in decisions:
            waits.append(decision['arbitration_wait_ms'])
            r = results.get(decision['output_id'])
            if r and confirmed(r):
                completed.append(r)
                cue_ack.append(r['completed_ms'] - begin)
                evidence, method = emission_link(decision, inputs, events)
                linkage[method] += 1
                trial_links.append(method)
                if evidence:
                    emit = min(ev['event'].get('confirmed_monotonic_ms',
                                               ev['event'].get('recognized_monotonic_ms', ev['received_ms']))
                               for ev in evidence)
                    emit_ack.append(r['completed_ms'] - emit)

        details.append(dict(
            trial_id=t['trial_id'],
            participant=t.get('participant', ''),
            split=t.get('split', ''),
            modality=t.get('modality', ''),
            policy=t.get('policy', ''),
            expected=t['expected'],
            recognized=rec,
            accepted=acc,
            recognition_ms=trial_recog,
            latency_link_methods=';'.join(trial_links),
            emitted_events=len(inputs),
            extra_events=max(0, len(inputs) - 1),
            accepted_decisions=len(accepts),
            no_op=sum(bool(x.get('no_op')) for x in accepts),
            confirmed_commands=len(completed),
            false_input_events=len(inputs) if t['expected'] == 'NONE' else 0,
            false_accepted_commands=len(accepts) if t['expected'] == 'NONE' else 0,
            duration_s=round((end - begin) / 1000.0, 3),
        ))

    none_rows = [x for x in details if x['expected'] == 'NONE']
    none_min = sum(x['duration_s'] for x in none_rows) / 60.0
    confirmed_total = sum(confirmed(results[cid]) for cid in sent if cid in results)
    report = dict(
        analysis_version='v3-1',
        valid_trials=len(valid),
        invalid_trials_excluded=sum(not t.get('valid', True) for t in raw_trials),
        latency_linkage=linkage,
        input_events_outside_valid_trial_windows=sum(
            e.get('kind') == 'input' and not any(t['start_ms'] <= e.get('received_ms', -1) < t['end_ms'] for t in valid)
            for e in events),
        recognition=classification(truth, recognized),
        post_arbitration=classification(truth, accepted),
        false_activation=dict(
            observation_minutes=round(none_min, 3),
            emitted_events=sum(x['false_input_events'] for x in none_rows),
            accepted_commands=sum(x['false_accepted_commands'] for x in none_rows),
            accepted_per_minute=round(sum(x['false_accepted_commands'] for x in none_rows) / none_min, 4) if none_min else None,
        ),
        execution=dict(
            sent=len(sent),
            confirmed=confirmed_total,
            success_rate=round(confirmed_total / len(sent), 4) if sent else None,
            stale=status_counts['stale'],
            unknown=status_counts['unknown'],
            node_rejected=status_counts['node_rejected'],
            gateway_rejected=status_counts['gateway_rejected'],
            superseded=len(superseded),
            expired_before_send=status_counts['expired_before_send'],
            missing_results=status_counts['missing_result'],
            no_ops=sum(x['no_op'] for x in details),
            total_coap_retransmissions=sum(retx),
            mean_coap_retransmissions=round(sum(retx) / len(retx), 4) if retx else None,
        ),
        latency=dict(
            recognition_stage=percentiles(recog_ms),
            action_start_to_emit=percentiles(action_to_emit_ms),
            arbitration_wait=percentiles(waits),
            queue_wait=percentiles(queue_ms),
            http_send_to_completion=percentiles(http_ms),
            gateway_coap_rtt=percentiles(coap_ms),
            recognizer_emit_to_ack=percentiles(emit_ack),
            cue_to_ack_including_human_reaction=percentiles(cue_ack),
        ),
        limits=[
            'Recognition stage: dwell+callback for gesture; endpoint_delay_ms for voice (full utterance span in action_start_to_emit).',
            'Emission latency starts at the earliest linked input, never at a held-state heartbeat.',
            'NONE predictions on true commands count as misses (FN) in command accuracy and Macro-F1.',
            'Latency percentiles cover confirmed commands only; stale/unknown/superseded are counted separately.',
            'Host and VM intervals use their own monotonic clocks; absolute timestamps are never subtracted across machines.',
            'No-op ACCEPT is not counted as a transmitted or executed network command.',
        ],
    )
    return report, details


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path, required=True)
    args = parser.parse_args()
    eventfiles = list((args.session / 'live').glob('arbitration_*/events.jsonl'))
    if len(eventfiles) != 1:
        parser.error('Expected exactly one events.jsonl in session/live/arbitration_*')
    report, details = analyze(read_jsonl(args.session / 'trials.jsonl'), read_jsonl(eventfiles[0]))
    out = args.session / 'analysis'
    out.mkdir(exist_ok=True)
    (out / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    write_csv(out / 'trial_details.csv', details)
    for key in ('recognition', 'post_arbitration'):
        c = report[key]
        write_csv(out / f'{key}_per_class.csv', c['per_class'])
        write_csv(out / f'{key}_confusion.csv',
                  [dict(expected=t, **c['matrix'][t]) for t in list(LABELS) + ['NONE']],
                  ['expected'] + list(LABELS) + ['NONE'])
    lines = [
        '# Experiment Results', '',
        f'- Valid trials: {report["valid_trials"]} (excluded: {report["invalid_trials_excluded"]})',
        f'- Inputs outside valid windows: {report["input_events_outside_valid_trial_windows"]}',
        f'- Emission linkage: {json.dumps(report["latency_linkage"])}',
        '', '| Stage | Command accuracy | Macro-F1 (6 classes) |', '|---|---:|---:|',
    ]
    for key in ('recognition', 'post_arbitration'):
        c = report[key]
        lines.append(f'| {key} | {c["command_accuracy"]} | {c["macro_f1"]:.4f} |')
    lines += ['', f'Execution: `{json.dumps(report["execution"])}`', '',
              f'False activation: `{json.dumps(report["false_activation"])}`', '',
              '| Latency stage | n | Mean ms | Median ms | p95 ms |', '|---|---:|---:|---:|---:|']
    for name, val in report['latency'].items():
        lines.append(f'| {name} | {val["n"]} | {val["mean_ms"]} | {val["median_ms"]} | {val["p95_ms"]} |')
    lines += ['', '## Limits', ''] + [f'- {item}' for item in report['limits']]
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(out)


if __name__ == '__main__':
    main()
