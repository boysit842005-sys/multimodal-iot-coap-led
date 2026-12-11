"""End-to-end and unit tests for the protocol-v3 experiments toolkit."""
from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

import analyze
import collect_environment
import compare_runs
import concurrent_probe
import gateway
import import_mote_log
import make_plan
import network_probe
import parse_cooja_logs
import plot_results
import replay_arbitration
from common import check_gateway_v3, label, percentiles, sample_stats, write_csv
from test_gateway_e2e import FakeNode


@pytest.fixture(scope='module')
def live_gateway():
    nodes = {d: FakeNode() for d in (1, 2, 3)}
    for n in nodes.values():
        n.start()
    addr_to_port = {f'fd00::{d}': nodes[d].port for d in nodes}
    orig_put, orig_get = gateway.coap_put, gateway.coap_get

    def _put(address, action, command_id, seq, timeout=10.0, port=5683):
        return orig_put('::1', action, command_id, seq, timeout=timeout,
                        port=addr_to_port.get(address, port))

    def _get(address, timeout=3.0, port=5683):
        return orig_get('::1', timeout=timeout, port=addr_to_port.get(address, port))

    gateway.coap_put, gateway.coap_get = _put, _get
    server = gateway.make_server('127.0.0.1', 0, nodes={d: f'fd00::{d}' for d in nodes}, timeout=4.0)
    server.setup_token = 'tok'
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield nodes, f'http://127.0.0.1:{server.server_address[1]}'
    finally:
        server.shutdown()
        gateway.coap_put, gateway.coap_get = orig_put, orig_get
        for n in nodes.values():
            n.sock.close()


def test_common_stats_and_labels():
    assert label(1, 'ON') == 'C1' and label(3, 'OFF') == 'C6' and label(9, 'ON') == 'NONE'
    s = sample_stats([10.0, 20.0, 30.0])
    assert (s['n'], s['mean'], s['std']) == (3, 20.0, 10.0)
    p = percentiles([10.0, 20.0, 30.0, 40.0])
    assert (p['n'], p['median_ms'], p['p95_ms']) == (4, 25.0, 38.5)


def test_make_plan_deterministic():
    p1 = make_plan.build_plan('P01', 'voice', 'test', seed=261, repeats=2, none_count=3)
    p2 = make_plan.build_plan('P01', 'voice', 'test', seed=261, repeats=2, none_count=3)
    assert p1 == p2 and len(p1['trials']) == 15
    assert sum(t['expected'] == 'NONE' for t in p1['trials']) == 3


def test_replay_arbitration_zero_mismatches():
    rows, _ = replay_arbitration.run_suite()
    assert len(rows) == 180
    assert all(r['passed'] for r in rows), [r for r in rows if not r['passed']][:3]


def test_network_probe_v3_sequential_and_parallel(live_gateway):
    _, url = live_gateway
    health, timeout = check_gateway_v3(url)
    assert health['protocol'] == 3 and timeout >= 6.0
    for mode in ('sequential', 'parallel'):
        records, elapsed = network_probe.run_probe(url, cycles=1, interval=0.0, mode=mode,
                                                   http_timeout=timeout)
        summary = network_probe.summarize(records, elapsed)
        assert summary['sent'] == 6 and summary['confirmed'] == 6
        assert summary['delivery_rate'] == 1.0 and summary['stale'] == 0
        assert summary['goodput_cmd_per_s'] > 0 and summary['coap_rtt']['n'] == 6


def test_concurrent_probe_policies_offline_and_live(live_gateway):
    _, url = live_gateway
    # Offline virtual clock: verify conflict & delta_t boundary across all 3 policies.
    for policy, expected_at_0 in (('fcfs', [(1, 'OFF'), (1, 'ON')]),
                                  ('priority', [(1, 'OFF')]),
                                  ('fusion', [])):
        r0 = concurrent_probe.run_trial(
            'conflict_same_node', (1, 'OFF', 0.92), (1, 'ON', 0.95),
            delta_ms=0, repeat=1, policy=policy, priority_source='gesture',
            window_ms=300, accept_threshold=0.75, priority_fallback=False,
            speech_ms=500, endpoint_ms=300, sender=None, wait_timeout=8.0,
        )
        assert r0['resolution_match'] and sorted(r0['accepted_actions']) == sorted(expected_at_0)
        assert r0['flapping'] == (policy == 'fcfs')

        r500 = concurrent_probe.run_trial(
            'conflict_same_node', (1, 'OFF', 0.92), (1, 'ON', 0.95),
            delta_ms=500, repeat=1, policy=policy, priority_source='gesture',
            window_ms=300, accept_threshold=0.75, priority_fallback=False,
            speech_ms=500, endpoint_ms=300, sender=None, wait_timeout=8.0,
        )
        assert r500['resolution_match'] and len(r500['accepted_actions']) == 2

    # Live through GatewaySender -> gateway.py -> FakeNode (fast speech timing).
    from command_seq import SequenceAllocator
    from main import GatewaySender
    sender = GatewaySender(url, (1, 2, 3), timeout=8.0, seq_allocator=SequenceAllocator())
    sender.start()
    try:
        live_row = concurrent_probe.run_trial(
            'conflict_same_node', (1, 'OFF', 0.92), (1, 'ON', 0.95),
            delta_ms=0, repeat=1, policy='priority', priority_source='gesture',
            window_ms=300, accept_threshold=0.75, priority_fallback=False,
            speech_ms=150, endpoint_ms=100, sender=sender, wait_timeout=8.0,
        )
    finally:
        sender.close()
    assert live_row['resolution_match'] and live_row['commands_sent'] == 1
    assert live_row['commands_confirmed'] == 1 and not live_row['flapping']
    assert live_row['mean_coap_rtt_ms'] is not None


def test_analyze_breaks_down_recognition_and_v3_outcomes():
    trials = [
        dict(trial_id='t1', participant='P01', split='test', modality='gesture',
             policy='priority', expected='C1', start_ms=1000.0, end_ms=5000.0, valid=True),
        dict(trial_id='t2', participant='P01', split='test', modality='gesture',
             policy='priority', expected='NONE', start_ms=6000.0, end_ms=12000.0, valid=True),
    ]
    events = [
        dict(kind='input', received_ms=1500.0, event=dict(
            command_id='g-1', source='gesture', device_id=1, action='ON', confidence=0.9,
            capture_monotonic_ms=1480.0, stable_hold_ms=300.0, confirmed_monotonic_ms=1498.0)),
        dict(kind='decision', received_ms=1500.0, decided_ms=1500.0, output_id='out-1',
             outcome='ACCEPT', device_id=1, action='ON', actuate=True, no_op=False,
             arbitration_wait_ms=0.0, origin_input_ids=['g-1'], input_ids=['g-1']),
        dict(kind='network_sent', command_id='out-1', device_id=1, action='ON',
             queued_ms=1501.0, sent_ms=1502.0),
        dict(kind='network_result', command_id='out-1', device_id=1, action='ON',
             transport_status='executed', completed_ms=1580.0, sent_ms=1502.0,
             response=dict(executed=True, command_id_verified=True, node_command_id='out-1',
                           state='ON', coap_code='2.04', coap_elapsed_ms=62.5, retransmissions=1)),
    ]
    report, details = analyze.analyze(trials, events)
    assert report['recognition']['command_accuracy'] == 1.0
    assert report['execution']['confirmed'] == 1 and report['execution']['total_coap_retransmissions'] == 1
    assert report['latency']['recognition_stage']['median_ms'] == pytest.approx(318.0)
    assert report['latency']['gateway_coap_rtt']['median_ms'] == pytest.approx(62.5)
    assert details[0]['recognition_ms'] == pytest.approx(318.0)


def test_mote_powertracker_and_radiologger_parsers():
    mote_log = '\n'.join([
        '00:10.123 ID:4 [BOOT] /actuator protocol v3 (seq,id,ON|OFF)',
        '00:12.400 ID:4 [ACTUATOR] seq=100 id=abc123 result=applied state=ON',
        '00:12.900 ID:4 [ACTUATOR] seq=100 id=abc123 result=dup state=ON',
        '00:13.200 ID:4 [ACTUATOR] seq=99 id=old1 result=stale last=100 state=ON',
        '00:15.000 ID:4 [NETSTAT] parent=1 etx=192 rank=512 queue=2 mac_retx=3',
        '00:25.000 ID:4 [NETSTAT] parent=5 etx=256 rank=768 queue=4 mac_retx=5',
    ])
    act, net = import_mote_log.parse_mote_log(mote_log)
    assert len(act) == 3 and [r['result'] for r in act] == ['applied', 'dup', 'stale']
    assert len(net) == 2

    msum, _ = parse_cooja_logs.summarize_mote_log(mote_log)
    assert msum['etx']['mean'] == pytest.approx(1.75)  # (192 + 256) / 128 / 2
    assert msum['parent_switches'] == 1
    assert msum['queue_occupancy']['mean'] == pytest.approx(3.0)
    assert msum['mac_retransmissions_max'] == 5

    pt_text = '\n'.join([
        'Sky 4 ON 2.50% TX 0.50% RX 2.00% INT 0.10%',
        'Sky 5 ON 3.50% TX 0.70% RX 2.80% INT 0.05%',
    ])
    pt = parse_cooja_logs.parse_powertracker(pt_text)
    assert pt['radio_duty_cycle_pct']['mean'] == pytest.approx(3.0)
    assert pt['est_radio_power_mw']['mean'] > 0

    # Two 802.15.4 Data frames with 6LoWPAN FRAG1 (0xc0) and FRAGN (0xe0) + 1 ACK (5 B).
    # FCF=0x41 0x88 (Data, PAN comp, short dst/src -> 9-byte MAC hdr before payload).
    rl_text = '\n'.join([
        'Time\tFrom\tTo\tData',
        '00:01.000\t1\t4\t95: 41 88 01 cd ab 04 00 01 00 c0 78 00 01 7e',
        '00:01.010\t4\t1\t5: 02 00 01 aa bb',
        '00:01.020\t1\t4\t42: 41 88 02 cd ab 04 00 01 00 e0 78 00 01 0a',
    ])
    rl = parse_cooja_logs.parse_radiologger(rl_text, app_payload_bytes=46)
    assert rl['total_frames'] == 3 and rl['data_frames'] == 2 and rl['ack_frames'] == 1
    assert rl['fragmented_frames'] == 2 and rl['fragmentation_rate_pct'] == 100.0
    assert rl['protocol_overhead_pct'] > 60.0 and rl['radio_throughput_Bps'] > 0


def test_compare_runs_five_seeds_and_plot_results(tmp_path: Path):
    # Create 5 synthetic seed runs across 2 conditions + concurrent runs + plot them.
    net_dirs = []
    for cond, base_pdr, base_rtt, base_rdc in (('light_nullrdc', 1.0, 70.0, 100.0),
                                               ('cong_contikimac8', 0.9, 210.0, 4.5)):
        for seed in (101, 202, 303, 404, 505):
            d = tmp_path / f'{cond}_seed{seed}'
            d.mkdir()
            (d / 'condition.json').write_text(json.dumps(dict(arguments=dict(
                condition=cond, simulation_seed=str(seed), mac='nullmac', rdc='nullrdc',
            ))), encoding='utf-8')
            reqs = [dict(executed=i < int(10 * base_pdr), http_rtt_ms=base_rtt + 15 + (seed % 7),
                         coap_rtt_ms=base_rtt + (seed % 7), retransmissions=0 if base_pdr == 1.0 else 1)
                    for i in range(10)]
            (d / 'requests.jsonl').write_text('\n'.join(json.dumps(r) for r in reqs) + '\n', encoding='utf-8')
            (d / 'summary.json').write_text(json.dumps(dict(
                sent=10, confirmed=int(10 * base_pdr), delivery_rate=base_pdr,
                mean_retransmissions=0.0 if base_pdr == 1.0 else 1.0, goodput_cmd_per_s=1.2,
            )), encoding='utf-8')
            (d / 'cooja_metrics.json').write_text(json.dumps(dict(
                mote=dict(etx=dict(mean=1.0 if base_pdr == 1.0 else 1.6), queue_occupancy=dict(mean=0.5)),
                powertracker=dict(radio_duty_cycle_pct=dict(mean=base_rdc), est_radio_power_mw=dict(mean=base_rdc * 0.6)),
                radiologger=dict(protocol_overhead_pct=72.0, fragmentation_rate_pct=100.0),
            )), encoding='utf-8')
            net_dirs.append(d)

    conc_dirs = []
    for policy in ('fcfs', 'priority'):
        d = tmp_path / f'conc_{policy}'
        d.mkdir()
        (d / 'condition.json').write_text(json.dumps(dict(arguments=dict(condition='light'))), encoding='utf-8')
        rows = [concurrent_probe.run_trial(
            'conflict_same_node', (1, 'OFF', 0.92), (1, 'ON', 0.95),
            delta_ms=dt, repeat=1, policy=policy, priority_source='gesture',
            window_ms=300, accept_threshold=0.75, priority_fallback=False,
            speech_ms=500, endpoint_ms=300, sender=None, wait_timeout=8.0,
        ) for dt in (0, 100, 300, 500)]
        (d / 'trials.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
        conc_dirs.append(d)

    comp = tmp_path / 'comparison'
    comp.mkdir()
    seed_rows, comp_rows = compare_runs.aggregate_network_runs(net_dirs, comp)
    assert len(seed_rows) == 10 and len(comp_rows) == 2
    assert all(r['seeds'] == 5 for r in comp_rows)
    conc_rows = compare_runs.aggregate_concurrent_runs(conc_dirs, comp)
    assert len(conc_rows) == 8

    # Also write a tiny recognition_comparison.csv so all 3 plot types are exercised.
    write_csv(comp / 'recognition_comparison.csv', [
        dict(modality='voice', split='test', stage='accepted', accuracy=0.92, macro_f1=0.91,
             recognition_median_ms=680.0, recognition_p95_ms=920.0),
        dict(modality='gesture', split='test', stage='accepted', accuracy=0.96, macro_f1=0.96,
             recognition_median_ms=320.0, recognition_p95_ms=360.0),
    ])
    figs = plot_results.generate_plots(comp)
    assert len(figs) == 3 and all(p.is_file() and p.stat().st_size > 1000 for p in figs)


def test_collect_environment_checks_opencv_contrib():
    info = collect_environment.collect('VMware Workstation')
    assert 'opencv-contrib-python' in info['packages']
    assert 'command_seq.py' in info['source_sha256']
    assert 'experiments/concurrent_probe.py' in info['source_sha256']


def test_simultaneous_network_and_load_gen_e2e(live_gateway, tmp_path: Path):
    import load_gen
    import simultaneous_network

    nodes, url = live_gateway
    # Exercise load_gen.py briefly against FakeNode #1 on loopback IPv6.
    load_log = Path(load_gen.main([
        '--condition', 'smoke', '--seed', '1', '--pps', '20', '--duration', '0.25',
        '--devices', '1', '--port', str(nodes[1].port), '--report-s', '1.0',
        '--reply-timeout', '1.0', '--log-dir', str(tmp_path / 'load'),
        '--nodes', json.dumps({'1': '::1', '2': '::1', '3': '::1'}),
    ]))
    load_rows = [json.loads(line) for line in load_log.read_text(encoding='utf-8').splitlines() if line.strip()]
    summary = [r for r in load_rows if r['type'] == 'summary'][-1]
    assert summary['total']['sent'] >= 2 and summary['total']['received'] >= 1

    # Exercise simultaneous_network.py live through gateway + CoAP GET readback + compare_runs + plot_results.
    run_dir = simultaneous_network.main([
        '--condition', 'smoke', '--seed', '1', '--gateway-url', url,
        '--policies', 'fcfs', 'priority', '--kinds', 'conflict', '--dt-ms', '0',
        '--repeats', '1', '--speech-ms', '100', '--endpoint-ms', '80',
        '--gesture-hold-ms', '50', '--hold-keep-ms', '100', '--preroll-ms', '50',
        '--settle-ms', '20', '--gap-ms', '10', '--out', str(tmp_path / 'simultaneous'),
    ])
    comp = tmp_path / 'comp_sim'
    comp.mkdir()
    agg = compare_runs.aggregate_concurrent_runs([run_dir], comp)
    assert len(agg) == 2
    by_pol = {r['policy']: r for r in agg}
    assert by_pol['priority']['mean_commands_sent'] <= by_pol['fcfs']['mean_commands_sent']
    assert by_pol['priority']['bg_load_pdr_mean'] is not None
    figs = plot_results.generate_plots(comp)
    assert len(figs) == 1 and figs[0].is_file()
