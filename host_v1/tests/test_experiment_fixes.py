"""Regression tests for the experiment toolkit fixes (Cooja export formats,
per-seed aggregation, conflict winner, run_trials defaults)."""
import json
from pathlib import Path

import pytest

import compare_runs
import import_mote_log
import parse_cooja_logs
import simultaneous_network
from common import read_jsonl


def test_actuator_lines_with_and_without_cooja_prefix():
    text = '\n'.join([
        '01:21.700\tID:4\t[ACTUATOR] seq=7 id=a1 result=applied state=ON',   # Mote output > Save
        '[ACTUATOR] seq=8 id=a2 result=stale last=9 state=OFF',              # bare copied line
        '00:02.000\tID:5\t[BOOT] /actuator protocol v3 (seq,id,ON|OFF)',
    ])
    act, net = import_mote_log.parse_mote_log(text)
    assert [(r['mote_id'], r['seq'], r['result'], r['state']) for r in act] == [
        (4, 7, 'applied', 'ON'), (None, 8, 'stale', 'OFF')]
    assert act[0]['sim_time'] == '01:21.700' and act[1]['last_seq'] == 9 and net == []
    summary, _ = parse_cooja_logs.summarize_mote_log(text)
    assert summary['netstat_available'] is False and summary['etx']['mean'] is None


def test_radiologger_real_cooja_export_formats():
    # Radio messages > File > Save to file: time, from, to, "<len>: <analyzer text>".
    text = '\n'.join([
        '01:00.000\t1\t4\t 96: 15.4 D 0212.7401.0001.0101 0212.7404.0004.0404|FRAG1 101 [52]|IPHC ...',
        '01:00.010\t1\t4\t 37: 15.4 D 0212.7401.0001.0101 0212.7404.0004.0404|FRAGN 101 [6]',
        '01:00.050\t4\t-\t 70: 15.4 D 0212.7404.0004.0404 0212.7401.0001.0101|IPHC|IPv6|UDP 5683',
        '01:00.060\t5\t1\t  5: 0x02000177 AA',                                 # raw view, ACK
        '61000\t6\t1,4\t 60: 0x41C8B5CD ABFFFF02 1274',                        # ms time, raw data
    ])
    rl = parse_cooja_logs.parse_radiologger(text)
    assert rl['total_frames'] == 5 and rl['ack_frames'] == 1 and rl['data_frames'] == 4
    assert rl['fragmented_frames'] == 2 and rl['fragmentation_rate_pct'] == 50.0
    assert rl['data_frames_without_receiver'] == 1 and rl['no_receiver_pct'] == 25.0
    assert rl['duration_s'] == pytest.approx(1.0)       # 01:00.000 .. 61000 ms


def test_powertracker_radio_statistics_format():
    # PowerTracker.radioStatistics() text (what contiki_v1/powertracker_dump.js saves).
    text = '\n'.join([
        '# sim_ms=60000',
        'Sky_1 MONITORED 60000000 us', 'Sky_1 ON 60000000 us 100.00 %',
        'Sky_1 TX 600000 us 1.00 %', 'Sky_1 RX 1200000 us 2.00 %', 'Sky_1 INT 60000 us 0.10 %',
        'Sky_4 MONITORED 60000000 us', 'Sky_4 ON 60000000 us 100.00 %',
        'Sky_4 TX 300000 us 0.50 %', 'Sky_4 RX 900000 us 1.50 %', 'Sky_4 INT 0 us 0.00 %',
        'AVG ON 60000000 us 100.00 %',
    ])
    pt = parse_cooja_logs.parse_powertracker(text)
    assert [n['node'] for n in pt['nodes']] == ['Sky_1', 'Sky_4']
    assert pt['radio_duty_cycle_pct']['mean'] == pytest.approx(100.0)
    assert pt['nodes'][1]['radio_tx_pct'] == pytest.approx(0.5)


class _Trial:
    def __init__(self, decisions):
        self.decisions, self.cmds = decisions, {}


def _decision(outcome, action, t):
    return dict(outcome=outcome, device_id=1, action=action, decided_ms=t, reason='x',
                no_op=False, arbitration_wait_ms=1.0)


def test_conflict_winner_comes_from_decisions_not_from_the_led():
    spec = dict(kind='conflict')
    ambiguous = simultaneous_network.trial_metrics(
        spec, 1, 'ON', 1, 'OFF', {1: 'OFF'}, _Trial([_decision('AMBIGUOUS', None, 5.0)]), {1: 'OFF'}, 0.0)
    assert ambiguous['winner'] == 'none'        # LED kept OFF = gesture's request, yet nobody won
    fcfs = simultaneous_network.trial_metrics(
        spec, 1, 'ON', 1, 'OFF', {1: 'ON'},
        _Trial([_decision('ACCEPT', 'OFF', 1.0), _decision('ACCEPT', 'ON', 2.0)]), {1: 'ON'}, 0.0)
    assert fcfs['winner'] == 'voice'            # last command carried out


def _sim_run(root: Path, cond: str, seed: int, winners):
    d = root / f'{cond}_seed{seed}'
    d.mkdir()
    (d / 'condition.json').write_text(json.dumps(dict(kind='simultaneous', condition=cond, seed=seed,
                                                      arguments=dict(condition=cond))), encoding='utf-8')
    rows = [dict(policy='priority', kind='conflict', dt_ms=0.0, seed=seed, init_ok=True,
                 final_matches_intent=True, flips=1, commands_sent=1, executed_n=1, stale_n=0,
                 unknown_n=0, expired_n=0, superseded_n=0, retransmissions=[0], coap_rtt_ms=[70.0 + seed],
                 arbitration_wait_ms=[550.0], e2e_ms=1900.0 + seed, winner=w) for w in winners]
    (d / 'trials.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
    return d


def test_compare_runs_per_seed_mean_std_and_seed_check(tmp_path: Path):
    runs = [_sim_run(tmp_path, 'light', s, ['gesture', 'gesture', 'gesture', 'voice'] if s == 1
                     else ['gesture'] * 4) for s in (1, 2, 3, 4, 5)]
    runs += [_sim_run(tmp_path, 'congested', s, ['gesture', 'none']) for s in (1, 2, 3)]
    out = tmp_path / 'cmp'
    out.mkdir()
    rows = {r['condition']: r for r in compare_runs.aggregate_concurrent_runs(runs, out)}
    light, cong = rows['light'], rows['congested']
    assert light['seeds'] == 5 and light['seeds_ok'] is True and cong['seeds_ok'] is False
    # per-seed winner rates 0.75, 1, 1, 1, 1 -> mean 0.95
    assert light['winner_gesture_rate_seed_mean'] == pytest.approx(0.95)
    assert light['winner_gesture_rate_seed_std'] == pytest.approx(0.1118, abs=1e-4)
    assert cong['no_winner_rate'] == pytest.approx(0.5)
    by_seed = list((out / 'concurrent_by_seed.csv').read_text(encoding='utf-8-sig').splitlines())
    assert len(by_seed) == 1 + 8                    # header + 5 + 3 seeds


def test_run_trials_uses_main_defaults():
    import run_trials
    from main import build_parser
    main_parser = build_parser()
    for key in ('accept_threshold', 'voice_activity_floor', 'voice_activity_noise_ratio',
                'gateway_timeout', 'gateway_url', 'camera', 'policy', 'priority_source'):
        assert run_trials.MAIN.get_default(key) == main_parser.get_default(key)


def test_powertracker_parses_z1_and_alphanumeric_mote_names():
    text = '\n'.join([
        'Z1 4 ON 60000000 us 12.50 %',
        'Z1 4 TX 600000 us 1.00 %',
        'Z1 4 RX 1200000 us 2.00 %',
        'Exp5438 5 ON 4.00% TX 0.50% RX 3.50% INT 0.10%',
    ])
    pt = parse_cooja_logs.parse_powertracker(text)
    assert [n['node'] for n in pt['nodes']] == ['Exp5438_5', 'Z1_4']
    assert pt['radio_duty_cycle_pct']['mean'] == pytest.approx(8.25)


def test_radiologger_hex_edge_cases_and_unparsed_timestamp_ignored():
    # 64-bit extended addresses (FCF=0x41 0xCC -> 21-byte MAC hdr, byte 21 = 0xC0 FRAG1)
    # written with repeated 0x prefixes must not shift nibbles; unparsed row must not skew duration_s.
    mac_hdr_21 = ' '.join(f'0x{b}' for b in (
        '41', 'cc', '01', 'cd', 'ab',
        '04', '00', '04', '00', '04', '74', '12', '02',
        '01', '00', '01', '00', '01', '74', '12', '02',
    ))
    frag_payload = '0xC0 0x78 0x00 0x01'
    text = '\n'.join([
        '00:00.000\t1\t4\tNOTE: not a frame',
        f'01:00.000\t1\t4\t96: {mac_hdr_21} {frag_payload}',
        '01:02.000\t4\t1\t5: 0x02 0x00 0x01 0xaa 0xbb',
    ])
    rl = parse_cooja_logs.parse_radiologger(text)
    assert rl['total_frames'] == 2 and rl['data_frames'] == 1 and rl['ack_frames'] == 1
    assert rl['fragmented_frames'] == 1 and rl['duration_s'] == pytest.approx(2.0)


def test_compare_runs_unique_seeds_and_per_seed_bg_load(tmp_path: Path):
    # Two network folders accidentally sharing seed=1 must count as 1 unique seed (runs=2, seeds=1).
    load_dir = tmp_path / 'load'
    load_dir.mkdir()
    (load_dir / 'load_cong_seed1.jsonl').write_text(
        json.dumps(dict(type='summary', total=dict(pdr=0.5))) + '\n', encoding='utf-8')
    (load_dir / 'load_cong_seed2.jsonl').write_text(
        json.dumps(dict(type='summary', total=dict(pdr=1.0))) + '\n', encoding='utf-8')

    net_root = tmp_path / 'network'
    net_dirs = []
    for tag, seed in (('a', '1'), ('b', '1')):
        d = net_root / f'cong_seed{seed}_{tag}'
        d.mkdir(parents=True)
        (d / 'condition.json').write_text(json.dumps(dict(arguments=dict(
            condition='cong', simulation_seed=seed))), encoding='utf-8')
        (d / 'requests.jsonl').write_text(
            json.dumps(dict(executed=True, http_rtt_ms=50.0, coap_rtt_ms=40.0, node_lock_wait_ms=2.0)) + '\n',
            encoding='utf-8')
        (d / 'summary.json').write_text(json.dumps(dict(
            sent=1, confirmed=1, delivery_rate=1.0, mean_retransmissions=0.5, goodput_cmd_per_s=2.0)),
            encoding='utf-8')
        net_dirs.append(d)

    out = tmp_path / 'cmp'
    out.mkdir()
    _, comp = compare_runs.aggregate_network_runs(net_dirs, out)
    assert comp[0]['runs'] == 2 and comp[0]['seeds'] == 1 and comp[0]['seeds_ok'] is False
    assert comp[0]['bg_load_pdr_mean'] == pytest.approx(0.5)

    # Unequal trial counts across seed 1 (4 trials, bg=0.5) and seed 2 (1 trial, bg=1.0)
    # must still average bg_load_pdr_mean equally across seeds -> 0.75 (not 0.6).
    sim_root = tmp_path / 'simultaneous'
    sim_root.mkdir()
    s1 = _sim_run(sim_root, 'cong', 1, ['gesture'] * 4)
    s2 = _sim_run(sim_root, 'cong', 2, ['gesture'])
    crows = compare_runs.aggregate_concurrent_runs([s1, s2], out)
    assert crows[0]['bg_load_pdr_mean'] == pytest.approx(0.75)


def test_powertracker_comma_decimal_locale():
    # Java String.format("%2.2f") on a vi_VN / de_DE VM prints "2,50 %".
    text = '\n'.join(['Sky_4 ON 1500000 us 2,50 %', 'Sky_4 TX 300000 us 0,50 %',
                      'Sky_4 RX 900000 us 1,50 %', 'Sky 5 ON 3,50% TX 0,70% RX 2,80%'])
    pt = parse_cooja_logs.parse_powertracker(text)
    assert [(n['node'], n['radio_on_pct'], n['radio_tx_pct']) for n in pt['nodes']] == [
        ('Sky_4', 2.5, 0.5), ('Sky_5', 3.5, 0.7)]


def test_conflict_plot_keeps_the_two_scripts_apart(tmp_path: Path):
    import plot_results

    class Ax:
        def __init__(self):
            self.labels = []

        def errorbar(self, x, y, yerr=None, label=None, **kw):
            self.labels.append(label)

        def __getattr__(self, name):
            return lambda *a, **kw: None

    class Fig:
        def tight_layout(self):
            pass

        def savefig(self, path, dpi=None):
            Path(path).write_bytes(b'png')

    class Plt:
        def subplots(self, nrows, ncols, figsize=None):
            self.axes = [Ax() for _ in range(ncols)]
            return Fig(), self.axes

        def close(self, fig):
            pass

    rows = [dict(condition='light', policy='priority', scenario=s, delta_ms=str(dt),
                 mean_commands_sent='1', flapping_rate='0', winner_gesture_rate='1')
            for s in ('conflict', 'conflict_same_node') for dt in (0, 300)]
    plt = Plt()
    assert len(plot_results.plot_concurrent(rows, tmp_path, plt)) == 1
    assert sorted(plt.axes[0].labels) == ['priority [conflict]', 'priority [conflict_same_node]']


def test_extended_network_metrics_and_charts(tmp_path: Path):
    import plot_results
    from common import write_csv

    net_root = tmp_path / 'network'
    net_dirs = []
    for cond, pdr, rtt, gp, gp_bps, r_tp, frag in (
        ('light', 1.0, 60.0, 1.5, 69.0, 420.0, 50.0),
        ('congested', 0.85, 190.0, 0.9, 41.4, 980.0, 62.5),
    ):
        for seed in (1, 2, 3, 4, 5):
            d = net_root / f'{cond}_seed{seed}'
            d.mkdir(parents=True)
            (d / 'condition.json').write_text(json.dumps(dict(arguments=dict(
                condition=cond, simulation_seed=str(seed), mac='nullmac', rdc='nullrdc',
            ))), encoding='utf-8')
            reqs = [dict(executed=i < int(10 * pdr), http_rtt_ms=rtt + 20, coap_rtt_ms=rtt,
                         node_lock_wait_ms=1.0 if cond == 'light' else 45.0)
                    for i in range(10)]
            (d / 'requests.jsonl').write_text('\n'.join(json.dumps(r) for r in reqs) + '\n', encoding='utf-8')
            (d / 'summary.json').write_text(json.dumps(dict(
                sent=10, confirmed=int(10 * pdr), delivery_rate=pdr,
                mean_retransmissions=0.0 if cond == 'light' else 0.8,
                goodput_cmd_per_s=gp, goodput_payload_Bps=gp_bps,
            )), encoding='utf-8')
            (d / 'cooja_metrics.json').write_text(json.dumps(dict(
                mote=dict(netstat_available=False, etx=dict(mean=None), queue_occupancy=dict(mean=None)),
                powertracker=dict(radio_duty_cycle_pct=dict(mean=99.9), est_radio_power_mw=dict(mean=65.2)),
                radiologger=dict(protocol_overhead_pct=71.0, fragmentation_rate_pct=frag,
                                 no_receiver_pct=0.5 if cond == 'light' else 18.0,
                                 radio_throughput_Bps=r_tp),
            )), encoding='utf-8')
            net_dirs.append(d)

    sim_root = tmp_path / 'simultaneous'
    sim_dirs = []
    for seed in (1, 2, 3, 4, 5):
        d = sim_root / f'light_seed{seed}'
        d.mkdir(parents=True)
        (d / 'condition.json').write_text(json.dumps(dict(
            kind='simultaneous', condition='light', seed=seed, arguments=dict(condition='light'),
        )), encoding='utf-8')
        trows = [
            dict(policy='fcfs', kind='conflict', dt_ms=0.0, seed=seed, init_ok=True,
                 final_matches_intent=True, flips=2, commands_sent=2, executed_n=2, stale_n=0,
                 unknown_n=0, expired_n=0, superseded_n=0, retransmissions=[0, 0],
                 coap_rtt_ms=[60.0, 62.0], arbitration_wait_ms=[0.0, 0.0], e2e_ms=1780.0, winner='voice'),
            dict(policy='priority', kind='conflict', dt_ms=0.0, seed=seed, init_ok=True,
                 final_matches_intent=True, flips=1, commands_sent=1, executed_n=1, stale_n=0,
                 unknown_n=0, expired_n=0, superseded_n=0, retransmissions=[0],
                 coap_rtt_ms=[60.0], arbitration_wait_ms=[1400.0], e2e_ms=1790.0, winner='gesture'),
        ]
        (d / 'trials.jsonl').write_text('\n'.join(json.dumps(r) for r in trows) + '\n', encoding='utf-8')
        sim_dirs.append(d)

    comp = tmp_path / 'comparison'
    comp.mkdir()
    _, net_comp = compare_runs.aggregate_network_runs(net_dirs, comp)
    by_cond = {r['condition']: r for r in net_comp}
    assert by_cond['light']['goodput_payload_mean_Bps'] == pytest.approx(69.0)
    assert by_cond['light']['radio_throughput_mean_Bps'] == pytest.approx(420.0)
    assert by_cond['congested']['fragmentation_rate_mean_pct'] == pytest.approx(62.5)
    assert all(r['seeds_ok'] is True for r in net_comp)

    compare_runs.aggregate_concurrent_runs(sim_dirs, comp)
    write_csv(comp / 'recognition_comparison.csv', [
        dict(modality='voice', split='test', policy='priority', stage='accepted', command_trials=30,
             accuracy=0.93, macro_f1=0.92, false_accepted_per_minute=0.0,
             recognition_median_ms=705.0, recognition_p95_ms=910.0),
        dict(modality='gesture', split='test', policy='priority', stage='accepted', command_trials=30,
             accuracy=0.97, macro_f1=0.97, false_accepted_per_minute=0.0,
             recognition_median_ms=390.0, recognition_p95_ms=405.0),
    ])
    figs = plot_results.generate_plots(comp)
    assert len(figs) == 3 and all(p.is_file() and p.stat().st_size > 1000 for p in figs)
