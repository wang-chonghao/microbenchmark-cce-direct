#!/usr/bin/env python3
"""Run the report's six original Logit Grad unroll variants on DV121 CAmodel."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
UNROLLS = (1, 3, 4, 5, 6, 8)


def reference(x, dy):
    """epsilon=0 Logit gradient, including the archived special-value inputs."""
    if math.isnan(x):
        return math.nan
    if x < 0 or x > 1:
        return 0.0
    denominator = x*(1-x)
    if denominator == 0:
        if dy == 0:
            return math.nan
        return math.copysign(math.inf, math.copysign(1., dy)*math.copysign(1., denominator))
    value = dy/denominator
    try:
        return struct.unpack('<f', struct.pack('<f', value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def check(input_path, output_path):
    raw, data = input_path.read_bytes(), output_path.read_bytes()
    if len(raw) != 8192 or len(data) != 4096:
        raise ValueError('Logit Grad expects 1024 FP32 x + 1024 FP32 dy, 1024 FP32 output')
    values, actual = struct.unpack('<2048f', raw), struct.unpack('<1024f', data)
    failures, max_abs = [], 0.
    for i, (x, dy, observed) in enumerate(zip(values[:1024], values[1024:], actual)):
        expected = reference(x, dy)
        if math.isnan(expected):
            equal = math.isnan(observed)
        elif math.isinf(expected):
            equal = observed == expected
        else:
            error = abs(observed-expected)
            equal = math.isfinite(observed) and error <= 1e-5 + 2e-4*abs(expected)
            if math.isfinite(error):
                max_abs = max(max_abs, error)
        if not equal:
            failures.append(i)
    return dict(passed=not failures, elements=1024, mismatches=len(failures),
                first_failure_indices=failures[:16], max_finite_abs_error=max_abs,
                atol=1e-5, rtol=2e-4, formula='dy / (x*(1-x)); epsilon=0, outside [0,1] -> 0, NaN -> NaN')


def parse_timing(popped_paths, done_paths):
    starts, ends = {}, {}
    for paths, result, completed in [(popped_paths, starts, False), (done_paths, ends, True)]:
        for path in paths:
            for line in path.read_text(errors='replace').splitlines():
                if 'PUSHQ' not in line or not re.search(r'\bVF\b', line, re.I):
                    continue
                if completed and 'vf_execute_time' not in line:
                    continue
                cy = re.search(r'\[(\d+)\]', line)
                ident = re.search(r'\(ID:\s*(\d+)\)', line)
                pc = re.search(r'\(PC:\s*(0x[\da-f]+)\)', line, re.I)
                if not (cy and ident and pc):
                    raise ValueError('Unsupported VF timing log format')
                key = (int(ident[1]), pc[1].lower())
                cycle = int(cy[1])
                if key in result and result[key] != cycle:
                    raise ValueError('Repeated VF ID with different cycles; cannot pair safely')
                result[key] = cycle
    if not starts or starts.keys() != ends.keys():
        raise ValueError('Missing/unmatched VF start and completion records')
    events = [dict(id=k[0], pc=k[1], start=starts[k], end=ends[k], cycles=ends[k]-starts[k])
              for k in sorted(starts, key=starts.get)]
    if any(e['cycles'] <= 0 for e in events):
        raise ValueError('Nonpositive VF duration')
    return dict(vf_count=len(events), vf_cycles=sum(e['cycles'] for e in events),
                vf_span_cycles=max(ends.values())-min(starts.values()), vfs=events)


def summarize(out, unrolls, compile_only=False):
    records = []
    for u in unrolls:
        name = f'logit-u{u}_original'
        work = out/'_work'/name
        row = dict(unroll=u, case=name, status='missing', vf_cycles=None, vf_count=None, golden_passed=None)
        try:
            result = json.loads((work/'result.json').read_text())
            row['status'] = result['status']
            if compile_only:
                records.append(row)
                continue
            if result.get('returncode') != 0 or result['status'] != 'executed_unvalidated':
                raise ValueError('Case did not finish successfully; see console.log/debug.log/model.log')
            logs = result['logs']
            folder = (work/logs['directory']).resolve()
            row.update(parse_timing(
                [folder/f['file'] for f in logs['files'] if f['kind'] == 'instr_popped_log'],
                [folder/f['file'] for f in logs['files'] if f['kind'] == 'instr_log']))
            row['golden'] = check(work/'run/input_input.bin', work/'run/output_output.bin')
            row['guards_passed'] = (work/'run/guard_check.txt').read_text().startswith('pass:')
            row['golden_passed'] = row['golden']['passed'] and row['guards_passed']
            row['status'] = 'passed' if row['golden_passed'] else 'validation_failed'
            row['dump_directory'] = os.path.relpath(folder, out)
        except (OSError, ValueError, KeyError) as exc:
            row['status'] = 'failed'
            row['error'] = str(exc)
        records.append(row)
    (out/'logit_grad_summary.json').write_text(json.dumps(records, indent=2, allow_nan=False)+'\n')
    with (out/'logit_grad_summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['unroll', 'case', 'status', 'vf_cycles', 'vf_count', 'golden_passed'],
                                extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
    for row in records:
        print(f'U{row["unroll"]}: {row["status"]}, VF cycles={row["vf_cycles"]}, golden={row["golden_passed"]}')
    return all(r['status'] == ('compiled_only' if compile_only else 'passed') for r in records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path)
    p.add_argument('--unrolls', type=int, nargs='+', choices=UNROLLS, default=list(UNROLLS))
    p.add_argument('--cann-home', default=os.environ.get('CANN_HOME'))
    p.add_argument('--full-simulator-home', default=os.environ.get('FULL_SIMULATOR_HOME', ''))
    p.add_argument('--timeout', type=float, default=0, help='Per case seconds, 0=unlimited')
    p.add_argument('--compile-only', action='store_true')
    p.add_argument('--analyze-only', action='store_true', help='Rebuild summary for existing --output, no simulation')
    p.add_argument('--keep-all-dumps', action='store_true')
    a = p.parse_args()
    if not math.isfinite(a.timeout) or a.timeout < 0:
        p.error('--timeout must be finite and nonnegative')
    if a.analyze_only and not a.output:
        p.error('--analyze-only requires --output')
    us = sorted(set(a.unrolls))
    out = (a.output or ROOT/'results'/('a6_logit_grad_'+time.strftime('%Y%m%d_%H%M%S'))).resolve()
    if not a.analyze_only:
        if not a.cann_home or not Path(a.cann_home).is_dir():
            p.error('Set CANN_HOME to your compiler toolkit')
        if out.exists():
            p.error('Output already exists; use a new directory or --analyze-only')
        cmd = [sys.executable, str(ROOT/'run_a6_operators.py'), '--suite', 'spill',
               '--names', *[f'logit-u{u}_original' for u in us], '--output', str(out),
               '--cann-home', a.cann_home, '--full-simulator-home', a.full_simulator_home,
               '--timeout', str(a.timeout)]
        if a.compile_only:
            cmd.append('--compile-only')
        if a.keep_all_dumps:
            cmd.append('--keep-all-dumps')
        # Preserve the imported per-case flags; do not inherit unrelated experiments' flags.
        env = dict(os.environ, CCEC_EXTRA_FLAGS='')
        print('DV121 / Ascend910_9691; original Logit Grad only; misched=0; timeout='+str(a.timeout), flush=True)
        print('Inherited CCEC_EXTRA_FLAGS ignored; per-case manifest flags used.', flush=True)
        code = subprocess.run(cmd, cwd=ROOT, env=env).returncode
        if not out.exists():
            return code or 1
    elif not out.is_dir():
        p.error('--output does not exist')
    return 0 if summarize(out, us, a.compile_only) else 1


if __name__ == '__main__':
    raise SystemExit(main())
