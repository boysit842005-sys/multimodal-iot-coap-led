"""Aggregate real trial sessions, multi-seed network runs and concurrent sweeps.

Re-computes F1 and percentiles on pooled observations (never averages F1 or
percentiles), and reports across-seed mean/std for >= 5 independent Cooja runs.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from analyze import classification
from common import RESULTS, percentiles, read_jsonl, sample_stats, write_csv


def aggregate_sessions(session_paths: list[Path], out: Path) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for path in session_paths:
        details_csv = path / 'analysis' / 'trial_details.csv'
        with details_csv.open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                groups[(row['modality'], row['split'], row.get('policy', ''))].append(row)

    rows = []
    for (modality, split, policy), trials in sorted(groups.items()):
        recog_vals = [float(t['recognition_ms']) for t in trials if t.get('recognition_ms')]
        recog_pct = percentiles(recog_vals)
        for stage in ('recognized', 'accepted'):
            m = classification([t['expected'] for t in trials], [t[stage] for t in trials])
            none_rows = [t for t in trials if t['expected'] == 'NONE']
            minutes = sum(float(t['duration_s']) for t in none_rows) / 60.0
            false_acc = sum(int(t['false_accepted_commands']) for t in none_rows)
            rows.append(dict(
                modality=modality, split=split, policy=policy, stage=stage,
                command_trials=m['command_trials'],
                accuracy=m['command_accuracy'],
                macro_f1=m['macro_f1'],
                none_minutes=round(minutes, 3),
                false_accepted_per_minute=round(false_acc / minutes, 4) if minutes else None,
                recognition_median_ms=recog_pct['median_ms'],
                recognition_p95_ms=recog_pct['p95_ms'],
                participants=len({t['participant'] for t in trials}),
            ))
            tag = f'{modality}_{split}_{policy or "default"}_{stage}'
            write_csv(out / f'{tag}_per_class.csv', m['per_class'])
    if rows:
        write_csv(out / 'recognition_comparison.csv', rows)
    return rows


def aggregate_network_runs(run_paths: list[Path], out: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_cond_req: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_cond_seed: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seed_rows = []

    for path in run_paths:
        meta = json.loads((path / 'condition.json').read_text(encoding='utf-8'))['arguments']
        reqs = read_jsonl(path / 'requests.jsonl')
        summary = json.loads((path / 'summary.json').read_text(encoding='utf-8'))
        cooja_file = path / 'cooja_metrics.json'
        cooja = json.loads(cooja_file.read_text(encoding='utf-8')) if cooja_file.is_file() else {}

        cond = meta['condition']
        seed = meta['simulation_seed']
        bg = _load_bg_summary(path, cond, seed)
        bg_total = bg.get('total') or {}
        by_cond_req[cond].extend(reqs)
        confirmed = [r for r in reqs if r['executed']]
        coap_pct = percentiles([r['coap_rtt_ms'] for r in confirmed if r.get('coap_rtt_ms') is not None])
        http_pct = percentiles([r['http_rtt_ms'] for r in confirmed if r.get('http_rtt_ms') is not None])

        row = dict(
            condition=cond,
            seed=seed,
            mac=meta.get('mac', ''),
            rdc=meta.get('rdc', ''),
            check_rate=meta.get('check_rate', ''),
            topology=meta.get('topology', ''),
            sent=summary['sent'],
            confirmed=summary['confirmed'],
            delivery_rate=summary['delivery_rate'],
            stale=summary.get('stale', 0),
            unknown=summary.get('unknown', 0),
            mean_retransmissions=summary.get('mean_retransmissions'),
            # CoAP-level expected transmissions per command (the MAC has no ACKs with nullmac/nullrdc).
            coap_etx=(1 + summary['mean_retransmissions']) if summary.get('mean_retransmissions') is not None else None,
            # Gateway queue: time a command waited for the node's previous CoAP exchange.
            node_lock_wait_median_ms=percentiles([r.get('node_lock_wait_ms') for r in reqs
                                                  if r.get('node_lock_wait_ms') is not None])['median_ms'],
            goodput_cmd_per_s=summary.get('goodput_cmd_per_s'),
            goodput_payload_Bps=summary.get('goodput_payload_Bps'),
            coap_rtt_median_ms=coap_pct['median_ms'],
            coap_rtt_p95_ms=coap_pct['p95_ms'],
            http_rtt_median_ms=http_pct['median_ms'],
            http_rtt_p95_ms=http_pct['p95_ms'],
            etx_mean=(cooja.get('mote', {}).get('etx') or {}).get('mean'),
            queue_occ_mean=(cooja.get('mote', {}).get('queue_occupancy') or {}).get('mean'),
            radio_duty_cycle_pct=(cooja.get('powertracker', {}).get('radio_duty_cycle_pct') or {}).get('mean'),
            est_radio_power_mw=(cooja.get('powertracker', {}).get('est_radio_power_mw') or {}).get('mean'),
            protocol_overhead_pct=cooja.get('radiologger', {}).get('protocol_overhead_pct'),
            fragmentation_rate_pct=cooja.get('radiologger', {}).get('fragmentation_rate_pct'),
            no_receiver_pct=cooja.get('radiologger', {}).get('no_receiver_pct'),
            radio_throughput_Bps=cooja.get('radiologger', {}).get('radio_throughput_Bps'),
            netstat_available=cooja.get('mote', {}).get('netstat_available'),
            bg_load_pdr=bg_total.get('pdr'),
        )
        seed_rows.append(row)
        by_cond_seed[cond].append(row)

    comp_rows = []
    for cond, srows in sorted(by_cond_seed.items()):
        reqs = by_cond_req[cond]
        confirmed = [r for r in reqs if r['executed']]
        coap_pooled = percentiles([r['coap_rtt_ms'] for r in confirmed if r.get('coap_rtt_ms') is not None])
        http_pooled = percentiles([r['http_rtt_ms'] for r in confirmed if r.get('http_rtt_ms') is not None])

        def _s(field: str) -> dict[str, Any]:
            return sample_stats(r[field] for r in srows if r.get(field) is not None)

        unique_seeds = {str(r['seed']) for r in srows}
        pdr = _s('delivery_rate')
        retx = _s('mean_retransmissions')
        gp = _s('goodput_cmd_per_s')
        gp_bps = _s('goodput_payload_Bps')
        r_tp = _s('radio_throughput_Bps')
        etx = _s('etx_mean')
        qocc = _s('queue_occ_mean')
        rdc = _s('radio_duty_cycle_pct')
        pwr = _s('est_radio_power_mw')
        ovh = _s('protocol_overhead_pct')
        frag = _s('fragmentation_rate_pct')
        lost = _s('no_receiver_pct')
        cetx = _s('coap_etx')
        lock = _s('node_lock_wait_median_ms')
        coap_med_s = _s('coap_rtt_median_ms')
        bg_pdr = _s('bg_load_pdr')

        comp_rows.append(dict(
            condition=cond,
            runs=len(srows),
            seeds=len(unique_seeds),
            seeds_ok=len(unique_seeds) >= MIN_SEEDS,
            no_receiver_mean_pct=lost['mean'],
            no_receiver_std_pct=lost['std'],
            coap_etx_mean=cetx['mean'],
            coap_etx_std=cetx['std'],
            node_lock_wait_median_mean_ms=lock['mean'],
            node_lock_wait_median_std_ms=lock['std'],
            bg_load_pdr_mean=bg_pdr['mean'],
            total_sent=len(reqs),
            total_confirmed=len(confirmed),
            pooled_delivery_rate=round(len(confirmed) / len(reqs), 4) if reqs else None,
            delivery_rate_mean=pdr['mean'],
            delivery_rate_std=pdr['std'],
            coap_rtt_pooled_median_ms=coap_pooled['median_ms'],
            coap_rtt_pooled_p95_ms=coap_pooled['p95_ms'],
            coap_rtt_seed_median_mean_ms=coap_med_s['mean'],
            coap_rtt_seed_median_std_ms=coap_med_s['std'],
            http_rtt_pooled_median_ms=http_pooled['median_ms'],
            http_rtt_pooled_p95_ms=http_pooled['p95_ms'],
            mean_retransmissions_mean=retx['mean'],
            mean_retransmissions_std=retx['std'],
            goodput_cmd_s_mean=gp['mean'],
            goodput_cmd_s_std=gp['std'],
            goodput_payload_mean_Bps=gp_bps['mean'],
            goodput_payload_std_Bps=gp_bps['std'],
            radio_throughput_mean_Bps=r_tp['mean'],
            radio_throughput_std_Bps=r_tp['std'],
            etx_mean=etx['mean'],
            etx_std=etx['std'],
            queue_occ_mean=qocc['mean'],
            queue_occ_std=qocc['std'],
            radio_duty_cycle_mean_pct=rdc['mean'],
            radio_duty_cycle_std_pct=rdc['std'],
            est_radio_power_mean_mw=pwr['mean'],
            est_radio_power_std_mw=pwr['std'],
            protocol_overhead_mean_pct=ovh['mean'],
            protocol_overhead_std_pct=ovh['std'],
            fragmentation_rate_mean_pct=frag['mean'],
            fragmentation_rate_std_pct=frag['std'],
        ))

    if seed_rows:
        write_csv(out / 'network_by_seed.csv', seed_rows)
        write_csv(out / 'network_comparison.csv', comp_rows)
        short = sorted({r['condition'] for r in comp_rows if not r['seeds_ok']})
        if short:
            print(f'WARNING: fewer than {MIN_SEEDS} unique seeds for network condition(s) {short} '
                  '(see "seeds" in network_comparison.csv).')
        dups = sorted({r['condition'] for r in comp_rows if r['runs'] != r['seeds']})
        if dups:
            print(f'WARNING: duplicate simulation_seed runs detected for condition(s) {dups}.')
    return seed_rows, comp_rows


def _load_bg_summary(run_dir: Path, cond: str, seed: Any) -> dict[str, Any]:
    """Find optional load_gen.py summary JSONL matching (condition, seed)."""
    candidates = [
        run_dir / f'load_{cond}_seed{seed}.jsonl',
        run_dir.parent.parent / 'load' / f'load_{cond}_seed{seed}.jsonl',
    ]
    for path in candidates:
        if path.is_file():
            rows = read_jsonl(path)
            summaries = [r for r in rows if r.get('type') == 'summary']
            if summaries:
                return summaries[-1]
    return {}


MIN_SEEDS = 5          # project requirement: >= 5 independent Cooja seeds per condition


def _probe_winner(t: dict[str, Any]) -> str | None:
    """concurrent_probe conflict_same_node: gesture asks OFF, voice asks ON on device 1."""
    if t.get('scenario') != 'conflict_same_node':
        return None
    acts = [a for d, a in (t.get('accepted_actions') or []) if d == 1]
    if not acts:
        return 'none'
    return 'gesture' if acts[-1] == 'OFF' else 'voice'


def _normalize_concurrent_trial(t: dict[str, Any], is_sim: bool) -> dict[str, Any]:
    """Unify trial dicts from simultaneous_network.py and concurrent_probe.py."""
    if not is_sim:
        return dict(t, winner=_probe_winner(t))
    coap_vals = [float(v) for v in (t.get('coap_rtt_ms') or []) if v is not None]
    wait_vals = [float(v) for v in (t.get('arbitration_wait_ms') or []) if v is not None]
    retx_vals = [int(v) for v in (t.get('retransmissions') or []) if v is not None]
    return dict(
        policy=t['policy'],
        scenario=t['kind'],
        delta_ms=float(t['dt_ms']),
        seed=t.get('seed'),
        resolution_match=bool(t.get('final_matches_intent')),
        flapping=int(t.get('flips', 0)) >= 2,
        flips=int(t.get('flips', 0)),
        commands_sent=int(t.get('commands_sent', 0)),
        commands_confirmed=int(t.get('executed_n', 0)),
        stale=int(t.get('stale_n', 0)),
        unknown=int(t.get('unknown_n', 0)),
        expired=int(t.get('expired_n', 0)),
        superseded=int(t.get('superseded_n', 0)),
        coap_retransmissions=sum(retx_vals),
        coap_rtts=coap_vals,
        wait_vals=wait_vals,
        max_e2e_from_start_ms=t.get('e2e_ms'),
        winner=t.get('winner'),
        lock_wait_vals=[float(v) for v in (t.get('node_lock_wait_ms') or []) if v is not None],
    )


def _concurrent_cell(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Rates of one (condition, policy, scenario, delta) cell over the given trials."""
    n = len(items)
    sent = sum(int(x['commands_sent']) for x in items)
    conf = sum(int(x['commands_confirmed']) for x in items)
    conflict = [x for x in items if x.get('winner') is not None]
    return dict(
        trials=n,
        resolution_match_rate=round(sum(bool(x['resolution_match']) for x in items) / n, 4),
        flapping_rate=round(sum(bool(x['flapping']) for x in items) / n, 4),
        mean_commands_sent=round(sent / n, 3),
        delivery_rate=round(conf / sent, 4) if sent else None,
        e2e_median_ms=percentiles([x['max_e2e_from_start_ms'] for x in items
                                   if x.get('max_e2e_from_start_ms') is not None])['median_ms'],
        winner_gesture_rate=(round(sum(x['winner'] == 'gesture' for x in conflict) / len(conflict), 4)
                             if conflict else None),
        winner_voice_rate=(round(sum(x['winner'] == 'voice' for x in conflict) / len(conflict), 4)
                           if conflict else None),
        no_winner_rate=(round(sum(x['winner'] == 'none' for x in conflict) / len(conflict), 4)
                        if conflict else None),
    )


SEED_METRICS = ('resolution_match_rate', 'flapping_rate', 'mean_commands_sent', 'delivery_rate',
                'e2e_median_ms', 'winner_gesture_rate', 'winner_voice_rate', 'no_winner_rate')


def aggregate_concurrent_runs(run_paths: list[Path], out: Path) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, float], list[dict[str, Any]]] = defaultdict(list)
    for path in run_paths:
        raw_meta = json.loads((path / 'condition.json').read_text(encoding='utf-8'))
        is_sim = raw_meta.get('kind') == 'simultaneous'
        args_meta = raw_meta.get('arguments') or {}
        cond = raw_meta.get('condition') or args_meta.get('condition', 'local')
        seed = raw_meta.get('seed', args_meta.get('simulation_seed', '0'))
        bg = _load_bg_summary(path, cond, seed)
        bg_total = bg.get('total') or {}
        for t in read_jsonl(path / 'trials.jsonl'):
            if is_sim and not t.get('init_ok', True):
                continue
            nt = _normalize_concurrent_trial(t, is_sim)
            nt['seed'] = nt.get('seed', seed)
            nt['bg_pdr'] = bg_total.get('pdr')
            key = (cond, nt['policy'], nt['scenario'], float(nt['delta_ms']))
            grouped[key].append(nt)

    rows, seed_rows = [], []
    for (cond, policy, scenario, delta), items in sorted(grouped.items()):
        n = len(items)
        sent = sum(int(x['commands_sent']) for x in items)
        conf = sum(int(x['commands_confirmed']) for x in items)
        # One value per seed first, then mean/std across seeds (independent runs).
        per_seed: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for x in items:
            per_seed[str(x.get('seed', '0'))].append(x)
        cells = []
        for seed, seed_items in sorted(per_seed.items()):
            cell = dict(condition=cond, policy=policy, scenario=scenario, delta_ms=delta, seed=seed,
                        **_concurrent_cell(seed_items))
            cells.append(cell)
            seed_rows.append(cell)
        across = {}
        for key in SEED_METRICS:
            st = sample_stats(c[key] for c in cells if c[key] is not None)
            across[f'{key}_seed_mean'] = st['mean']
            across[f'{key}_seed_std'] = st['std']
        pooled = _concurrent_cell(items)
        coap_list = [v for x in items for v in (
            x['coap_rtts'] if 'coap_rtts' in x
            else ([x['mean_coap_rtt_ms']] if x.get('mean_coap_rtt_ms') is not None else [])
        )]
        wait_list = [v for x in items for v in (
            x['wait_vals'] if 'wait_vals' in x
            else ([x['max_arbitration_wait_ms']] if x.get('max_arbitration_wait_ms') is not None else [])
        )]
        coap_p = percentiles(coap_list)
        wait_p = percentiles(wait_list)
        e2e_p = percentiles([x['max_e2e_from_start_ms'] for x in items if x.get('max_e2e_from_start_ms') is not None])
        seeds = sorted(per_seed)
        # Take one background-load PDR per seed so unequal trial counts never bias the mean.
        bg_pdrs = [vals[0] for s_items in per_seed.values()
                   if (vals := [x['bg_pdr'] for x in s_items if x.get('bg_pdr') is not None])]
        rows.append(dict(
            condition=cond, policy=policy, scenario=scenario, delta_ms=delta,
            seeds=len(seeds), trials=n,
            resolution_match_rate=round(sum(bool(x['resolution_match']) for x in items) / n, 4),
            flapping_rate=round(sum(bool(x['flapping']) for x in items) / n, 4),
            mean_commands_sent=round(sent / n, 3),
            delivery_rate=round(conf / sent, 4) if sent else None,
            total_stale=sum(int(x.get('stale', 0)) for x in items),
            total_unknown=sum(int(x.get('unknown', 0)) for x in items),
            total_expired=sum(int(x.get('expired', 0)) for x in items),
            total_superseded=sum(int(x.get('superseded', 0)) for x in items),
            total_retransmissions=sum(int(x.get('coap_retransmissions', 0)) for x in items),
            arbitration_wait_median_ms=wait_p['median_ms'],
            coap_rtt_median_ms=coap_p['median_ms'],
            coap_rtt_p95_ms=coap_p['p95_ms'],
            e2e_median_ms=e2e_p['median_ms'],
            node_lock_wait_median_ms=percentiles([v for x in items for v in x.get('lock_wait_vals', [])])['median_ms'],
            winner_gesture_rate=pooled['winner_gesture_rate'],
            winner_voice_rate=pooled['winner_voice_rate'],
            no_winner_rate=pooled['no_winner_rate'],
            bg_load_pdr_mean=sample_stats(bg_pdrs)['mean'],
            seeds_ok=len(seeds) >= MIN_SEEDS,
            **across,
        ))
    if rows:
        write_csv(out / 'concurrent_comparison.csv', rows)
        write_csv(out / 'concurrent_by_seed.csv', seed_rows)
        short = sorted({r['condition'] for r in rows if not r['seeds_ok']})
        if short:
            print(f'WARNING: fewer than {MIN_SEEDS} seeds for condition(s) {short} '
                  '(see the "seeds" column of concurrent_comparison.csv).')
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sessions', type=Path, nargs='*', default=[])
    parser.add_argument('--network-runs', type=Path, nargs='*', default=[])
    parser.add_argument('--concurrent-runs', type=Path, nargs='*', default=[])
    parser.add_argument('--out', type=Path, default=RESULTS / 'comparison')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.sessions:
        aggregate_sessions(args.sessions, args.out)
    if args.network_runs:
        aggregate_network_runs(args.network_runs, args.out)
    if args.concurrent_runs:
        aggregate_concurrent_runs(args.concurrent_runs, args.out)
    print(args.out)


if __name__ == '__main__':
    main()
