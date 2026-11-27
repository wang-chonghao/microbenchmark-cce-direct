#!/usr/bin/env python3
"""Compare two VFSim predictions with a single-VF CAmodel run (completion IPC)."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from benchmarks.a6.analyze import parse_events, parse_exu
from plot_a6_ipc import unique


def prediction(path):
    events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    selected = [e for e in events if e['op_class'] == 'COMPUTE' and e['op'].startswith('V')]
    if len({e['inst_id'] for e in selected}) != len(selected):
        raise ValueError(f'Duplicate dynamic instruction IDs: {path}')
    return [{'cycle': e['cy'], 'op': 'RV_' + e['op']} for e in selected]


def window_ipc(counts, window):
    total, values = 0, []
    for i, count in enumerate(counts):
        total += count
        if i >= window:
            total -= counts[i-window]
        values.append(total/window)
    return values


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prediction', type=Path, required=True,
                   help='Directory containing comparison.json, global/ and local/')
    p.add_argument('--camodel', type=Path, required=True,
                   help='Single-VF directory containing core0.veccore0 dumps and vf_timing.json')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--soc', default='DV100')
    p.add_argument('--window', type=int, default=10)
    args = p.parse_args()
    if args.window <= 0:
        p.error('--window must be positive')
    cmp_path = args.prediction/'comparison.json'
    timing_path = args.camodel/'vf_timing.json'
    comparison = json.loads(cmp_path.read_text())
    timing = json.loads(timing_path.read_text())
    if timing['vf_count'] != 1:
        raise ValueError('Split multiple VF launches before comparing')
    inputs = [cmp_path, timing_path]
    curves = []
    for key, label, color in [('global', 'VFSim: global membar', '#2166ac'),
                              ('local', 'VFSim: local dependencies', '#2ca02c')]:
        path = args.prediction/key/'done_by_cycle.json'
        inputs.append(path)
        curves.append(dict(key=key, label=label, color=color, origin=0,
                           duration=comparison[key+'_cycles'], events=prediction(path)))
    exu_path = args.camodel/'core0.veccore0.rvec.EXU.dump'
    done_path = args.camodel/'core0.veccore0.instr_log.dump'
    inputs.extend([exu_path, done_path])
    routed, _ = unique([e for e in parse_exu(exu_path) if e['op'].startswith('RV_V')], True)
    keys = {(e['id'], e['op']) for e in routed}
    done, _ = unique([e for e in parse_events(done_path) if (e['id'], e['op']) in keys])
    if not keys or keys != {(e['id'], e['op']) for e in done}:
        raise ValueError('Incomplete CAmodel completion/EXU logs')
    curves.append(dict(key='camodel', label='CAmodel: global membar', color='#d95f02',
                       origin=timing['first_vf_start'], duration=timing['vf_total_cycles'], events=done))
    histograms = [Counter(e['op'] for e in c['events']) for c in curves]
    if not histograms[0] or any(h != histograms[0] for h in histograms[1:]):
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.with_suffix('.histogram_mismatch.json').write_text(json.dumps(
            {c['key']: dict(h) for c, h in zip(curves, histograms)}, indent=2)+'\n')
        raise ValueError(f'Instruction populations differ: {histograms}')
    end = max(c['duration'] for c in curves) + args.window
    for c in curves:
        counts = Counter(e['cycle']-c['origin'] for e in c['events'])
        if min(counts) < 0 or max(counts) > c['duration']:
            raise ValueError(f'Events outside VF boundaries: {c["key"]}')
        c['counts'] = [counts.get(cy, 0) for cy in range(end+1)]
        c['ipc'] = window_ipc(c['counts'], args.window)
        c['instructions'] = len(c.pop('events'))
        c['average_vf_ipc'] = c['instructions']/c['duration']
        c['first_completion'] = min(counts)
        c['last_completion'] = max(counts)
        assert c['ipc'][-1] == 0
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    args.output.mkdir(parents=True, exist_ok=False)
    fig, ax = plt.subplots(figsize=(12.8, 5.6), layout='constrained')
    for c in curves:
        ax.plot(range(end+1), c['ipc'], color=c['color'], lw=1.65,
                linestyle='--' if c['key'] == 'camodel' else '-',
                label=f'{c["label"]}  |  {c["duration"]} cycles')
    soc = {'A5': 'DV100', 'A6': 'DV121'}.get(args.soc.upper(), args.soc)
    ax.set(title=f'{soc} Softmax | FP32 8 x 1024 | Three-loop, 256-byte statistics stride',
           xlabel='Cycles since VF start', ylabel=f'Compute completion IPC ({args.window}-cycle trailing window)',
           xlim=(0, end), ylim=(0, max(max(c['ipc']) for c in curves)*1.28))
    ax.grid(alpha=.2)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper right', frameon=False, fontsize=10)
    fig.get_layout_engine().set(rect=(0, .06, 1, .94))
    fig.text(.07, .025, f'{curves[0]["instructions"]} matching compute instructions per curve. '
             'Loads/stores, predicates, loops and barriers excluded. Zero tail is display padding.', fontsize=9)
    for ext in ('png', 'svg'):
        fig.savefig(args.output/f'ipc_comparison.{ext}', dpi=180)
    plt.close(fig)
    with (args.output/'ipc_by_cycle.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['relative_cycle'] + [c['key']+suffix for c in curves
                                              for suffix in ('_completed', '_ipc', '_after_vf_end')])
        for cy in range(end+1):
            writer.writerow([cy] + [v for c in curves for v in
                                     (c['counts'][cy], c['ipc'][cy], int(cy > c['duration']))])
    summary = dict(metric='compute completion IPC', window=args.window,
                   alignment='VFSim cycle 0; CAmodel first_vf_start subtracted; no rescaling',
                   scope='VFSim COMPUTE V*; CAmodel RV_V* routed to EXU, matched by dynamic ID/op',
                   histogram=dict(histograms[0]), curves=[{k:v for k,v in c.items()
                   if k not in ('counts', 'ipc')} for c in curves],
                   inputs=[dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                           for p in inputs])
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(args.output/'ipc_comparison.png')


if __name__ == '__main__':
    main()
