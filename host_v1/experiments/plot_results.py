"""Generate report-ready PNG charts from compare_runs.py CSV outputs.

Uses headless matplotlib (Agg backend); skips any chart whose CSV is absent.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any


def _load_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def _num(val: Any) -> float | None:
    if val is None or val == '':
        return None
    try:
        return float(val)
    except ValueError:
        return None


def plot_modality(rows: list[dict[str, str]], out: Path, plt) -> list[Path]:
    created = []
    accepted = [r for r in rows if r.get('stage') == 'accepted'] or rows
    if not accepted:
        return created
    labels = [f"{r['modality']}\n({r['split']})" for r in accepted]
    acc = [(_num(r.get('accuracy')) or 0.0) * 100.0 for r in accepted]
    f1 = [(_num(r.get('macro_f1')) or 0.0) * 100.0 for r in accepted]
    recog_med = [_num(r.get('recognition_median_ms')) or 0.0 for r in accepted]
    recog_p95 = [_num(r.get('recognition_p95_ms')) or 0.0 for r in accepted]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
    x = list(range(len(labels)))
    w = 0.35
    ax1.bar([i - w / 2 for i in x], acc, width=w, label='Command Accuracy (%)')
    ax1.bar([i + w / 2 for i in x], f1, width=w, label='Macro-F1 (%)')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel('Score (%)')
    ax1.set_title('Voice vs Gesture Accuracy')
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)

    ax2.bar([i - w / 2 for i in x], recog_med, width=w, label='Median (ms)')
    ax2.bar([i + w / 2 for i in x], recog_p95, width=w, label='p95 (ms)')
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel('Recognition Latency (ms)')
    ax2.set_title('Voice vs Gesture Recognition Latency')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)

    fig.tight_layout()
    target = out / 'modality_comparison.png'
    fig.savefig(target, dpi=180)
    plt.close(fig)
    created.append(target)
    return created


def plot_network(rows: list[dict[str, str]], out: Path, plt) -> list[Path]:
    created = []
    if not rows:
        return created
    conds = [r['condition'] for r in rows]
    x = list(range(len(conds)))

    panels = [
        ('Delivery Rate (%)', 'delivery_rate_mean', 'delivery_rate_std', 100.0),
        ('CoAP RTT Median (ms)', 'coap_rtt_seed_median_mean_ms', 'coap_rtt_seed_median_std_ms', 1.0),
        ('Goodput (cmd/s)', 'goodput_cmd_s_mean', 'goodput_cmd_s_std', 1.0),
        ('Radio Throughput (B/s)', 'radio_throughput_mean_Bps', 'radio_throughput_std_Bps', 1.0),
        ('Mean CoAP Retransmissions', 'mean_retransmissions_mean', 'mean_retransmissions_std', 1.0),
        ('CoAP ETX (tx / cmd)', 'coap_etx_mean', 'coap_etx_std', 1.0),
        ('RPL ETX', 'etx_mean', 'etx_std', 1.0),
        ('Gateway Queue Wait (ms)', 'node_lock_wait_median_mean_ms', 'node_lock_wait_median_std_ms', 1.0),
        ('MAC Queue Occupancy', 'queue_occ_mean', 'queue_occ_std', 1.0),
        ('Frames Without Receiver (%)', 'no_receiver_mean_pct', 'no_receiver_std_pct', 1.0),
        ('Radio Duty Cycle (%)', 'radio_duty_cycle_mean_pct', 'radio_duty_cycle_std_pct', 1.0),
        ('Est. Radio Power (mW)', 'est_radio_power_mean_mw', 'est_radio_power_std_mw', 1.0),
        ('6LoWPAN Fragmentation (%)', 'fragmentation_rate_mean_pct', 'fragmentation_rate_std_pct', 1.0),
        ('Protocol Overhead (%)', 'protocol_overhead_mean_pct', 'protocol_overhead_std_pct', 1.0),
    ]
    active = [p for p in panels if any(_num(r.get(p[1])) is not None for r in rows)]
    if not active:
        return created

    cols = 2 if len(active) > 1 else 1
    nrows = (len(active) + cols - 1) // cols
    fig, axes = plt.subplots(nrows, cols, figsize=(5.4 * cols, 3.6 * nrows))
    if nrows == 1 and cols == 1:
        axes_list = [axes]
    else:
        axes_list = list(axes.flat)

    for ax, (title, m_key, s_key, scale) in zip(axes_list, active):
        means = [(_num(r.get(m_key)) or 0.0) * scale for r in rows]
        stds = [(_num(r.get(s_key)) or 0.0) * scale for r in rows]
        ax.bar(x, means, yerr=stds, capsize=4, alpha=0.88)
        ax.set_xticks(x)
        ax.set_xticklabels(conds, rotation=20, ha='right')
        ax.set_title(title)
        ax.grid(axis='y', alpha=0.3)
    for ax in axes_list[len(active):]:
        ax.axis('off')

    fig.tight_layout()
    target = out / 'network_comparison.png'
    fig.savefig(target, dpi=180)
    plt.close(fig)
    created.append(target)
    return created


def plot_concurrent(rows: list[dict[str, str]], out: Path, plt) -> list[Path]:
    created = []
    conflict = [r for r in rows if r.get('scenario') in ('conflict_same_node', 'conflict')]
    if not conflict:
        return created
    by_cond: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in conflict:
        by_cond[r.get('condition', 'default')].append(r)

    for cond, items in sorted(by_cond.items()):
        # simultaneous_network.py ('conflict') and concurrent_probe.py
        # ('conflict_same_node') measure different things: never merge them in one line.
        several = len({r.get('scenario') for r in items}) > 1
        by_pol: dict[str, list[dict[str, str]]] = defaultdict(list)
        for r in items:
            by_pol[f"{r['policy']} [{r.get('scenario')}]" if several else r['policy']].append(r)
        has_winner = any(_num(r.get('winner_gesture_rate')) is not None for r in items)
        has_e2e = any((_num(r.get('e2e_median_ms_seed_mean')) is not None
                       or _num(r.get('e2e_median_ms')) is not None) for r in items)
        ncols = 2 + int(has_winner) + int(has_e2e)
        fig, axes = plt.subplots(1, ncols, figsize=(5.2 * ncols, 4.2))
        ax1, ax2 = axes[0], axes[1]
        ax_win = axes[2] if has_winner else None
        ax_e2e = axes[2 + int(has_winner)] if has_e2e else None
        for policy, prows in sorted(by_pol.items()):
            prows.sort(key=lambda r: float(r['delta_ms']))
            ds = [float(r['delta_ms']) for r in prows]
            sent = [_num(r.get('mean_commands_sent_seed_mean')) if _num(r.get('mean_commands_sent_seed_mean')) is not None
                    else float(r['mean_commands_sent']) for r in prows]
            sent_err = [_num(r.get('mean_commands_sent_seed_std')) or 0.0 for r in prows]
            flap = [(_num(r.get('flapping_rate_seed_mean')) if _num(r.get('flapping_rate_seed_mean')) is not None
                     else float(r['flapping_rate'])) * 100.0 for r in prows]
            flap_err = [(_num(r.get('flapping_rate_seed_std')) or 0.0) * 100.0 for r in prows]
            ax1.errorbar(ds, sent, yerr=sent_err if any(sent_err) else None, marker='o', capsize=3, label=policy)
            ax2.errorbar(ds, flap, yerr=flap_err if any(flap_err) else None, marker='s', capsize=3, label=policy)
            if ax_win is not None:
                win = [(_num(r.get('winner_gesture_rate_seed_mean')) if _num(r.get('winner_gesture_rate_seed_mean')) is not None
                        else (_num(r.get('winner_gesture_rate')) or 0.0)) * 100.0 for r in prows]
                win_err = [(_num(r.get('winner_gesture_rate_seed_std')) or 0.0) * 100.0 for r in prows]
                ax_win.errorbar(ds, win, yerr=win_err if any(win_err) else None, marker='^', capsize=3, label=policy)
            if ax_e2e is not None:
                pts = [(float(r['delta_ms']),
                        _num(r.get('e2e_median_ms_seed_mean')) if _num(r.get('e2e_median_ms_seed_mean')) is not None
                        else _num(r.get('e2e_median_ms')),
                        _num(r.get('e2e_median_ms_seed_std')) or 0.0)
                       for r in prows]
                pts = [(d, y, e) for d, y, e in pts if y is not None]
                if pts:
                    e_ds, e_ys, e_errs = zip(*pts)
                    ax_e2e.errorbar(e_ds, e_ys, yerr=e_errs if any(e_errs) else None, marker='d', capsize=3, label=policy)
        ax1.set_xlabel('Delta t between gesture & voice start (ms)')
        ax1.set_ylabel('Mean commands sent / trial')
        ax1.set_title(f'Conflict Traffic ({cond})')
        ax1.legend()
        ax1.grid(alpha=0.3)

        ax2.set_xlabel('Delta t between gesture & voice start (ms)')
        ax2.set_ylabel('Flapping rate (%)')
        ax2.set_ylim(-5, 108)
        ax2.set_title(f'Opposite-Action Flapping ({cond})')
        ax2.legend()
        ax2.grid(alpha=0.3)

        if ax_win is not None:
            ax_win.set_xlabel('Delta t between gesture & voice start (ms)')
            ax_win.set_ylabel('Gesture win rate (%)')
            ax_win.set_ylim(-5, 108)
            ax_win.set_title(f'Conflict Winner: Gesture ({cond})')
            ax_win.legend()
            ax_win.grid(alpha=0.3)

        if ax_e2e is not None:
            ax_e2e.set_xlabel('Delta t between gesture & voice start (ms)')
            ax_e2e.set_ylabel('Median E2E delay (ms)')
            ax_e2e.set_title(f'Conflict E2E Delay ({cond})')
            ax_e2e.legend()
            ax_e2e.grid(alpha=0.3)

        fig.tight_layout()
        safe_cond = ''.join(c if c.isalnum() or c in '-_' else '_' for c in cond)
        target = out / f'concurrent_conflict_{safe_cond}.png'
        fig.savefig(target, dpi=180)
        plt.close(fig)
        created.append(target)
    return created


def generate_plots(comparison_dir: Path, out_dir: Path | None = None) -> list[Path]:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    target_dir = out_dir or (comparison_dir / 'figures')
    target_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    created.extend(plot_modality(_load_csv(comparison_dir / 'recognition_comparison.csv'), target_dir, plt))
    created.extend(plot_network(_load_csv(comparison_dir / 'network_comparison.csv'), target_dir, plt))
    created.extend(plot_concurrent(_load_csv(comparison_dir / 'concurrent_comparison.csv'), target_dir, plt))
    return created


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir', type=Path, required=True,
                        help='Directory containing CSV outputs from compare_runs.py')
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()
    created = generate_plots(args.dir, args.out)
    for path in created:
        print(path)
    if not created:
        print('No matching CSV files found to plot.')


if __name__ == '__main__':
    main()
