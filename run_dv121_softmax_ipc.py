#!/usr/bin/env python3
"""Run the stats256 FP32 softmax on DV121 CAmodel, validate and plot IPC."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import sys
import time

from benchmarks.a6.archive import archive_dumps
from run_a6_bench import run_command

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT/'op_kernel/dv121_softmax_ipc/softmax_fp32_stats256_a6.cce'
PREDICTION = ROOT/'benchmarks/a6/fixtures/softmax_stats256_fp32'
FLAGS = '-mllvm -cce-aicore-vec-misched=0'


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def verify_fixture():
    provenance = json.loads((PREDICTION/'provenance.json').read_text())
    for path, expected in [(SOURCE, provenance['source_sha256'])] + [
            (PREDICTION/r['file'], r['sha256']) for r in provenance['files']]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Source/prediction snapshot changed: {path}')


def prepare_input(directory):
    directory.mkdir()
    rng = random.Random(20261127)
    values = [0.75*row + math.sin(col*.11)*(1+.2*row)+rng.uniform(-.6,.6)
              for row in range(8) for col in range(1024)]
    (directory/'input_input.bin').write_bytes(struct.pack('<8192f', *values))


def check_output(run):
    raw = (run/'input_input.bin').read_bytes()
    output = (run/'output_output.bin').read_bytes()
    if len(raw) != 32768 or len(output) != 32768:
        raise ValueError('Expected FP32 8x1024 input and output (32768 bytes each)')
    values, actual = struct.unpack('<8192f', raw), struct.unpack('<8192f', output)
    expected = []
    for row in range(8):
        x = values[row*1024:(row+1)*1024]
        maximum = max(x)
        exps = [math.exp(v-maximum) for v in x]
        total = math.fsum(exps)
        expected.extend(v/total for v in exps)
    if not all(math.isfinite(v) for v in actual):
        raise ValueError('Nonfinite output')
    errors = [abs(a-b) for a, b in zip(actual, expected)]
    failures = [i for i, (err, ref) in enumerate(zip(errors, expected))
                if err > 1e-7 + 1e-4*abs(ref)]
    guard = (run/'guard_check.txt').read_text()
    return dict(passed=not failures and guard.startswith('pass:'),
                elements=8192, failed_elements=len(failures), first_failures=failures[:16],
                atol=1e-7, rtol=1e-4, max_abs_error=max(errors),
                max_rel_error=max(e/abs(v) for e, v in zip(errors, expected)),
                row_sum_max_error=max(abs(math.fsum(actual[r*1024:(r+1)*1024])-1) for r in range(8)),
                guards=guard.strip())


def vf_timing(directory):
    cycle_re = re.compile(r'\[(\d+)\]')
    starts, ends = set(), set()
    for line in (directory/'core0.veccore0.instr_popped_log.dump').read_text().splitlines():
        if 'PUSHQ' in line and re.search(r'\bVF\b', line, re.I):
            m = cycle_re.search(line)
            if m:
                starts.add(int(m[1]))
    for line in (directory/'core0.veccore0.instr_log.dump').read_text().splitlines():
        if 'vf_execute_time' in line:
            m = cycle_re.search(line)
            if m:
                ends.add(int(m[1]))
    if len(starts) != 1 or len(ends) != 1 or min(ends) <= min(starts):
        raise ValueError(f'Expected one complete VF, got starts={sorted(starts)}, ends={sorted(ends)}')
    return dict(first_vf_start=min(starts), last_vf_end=min(ends),
                vf_total_cycles=min(ends)-min(starts), vf_count=1)


def collect_logs(work, out, keep_all):
    record = archive_dumps(work, out/'dumps', dict(op='softmax', name='dv121_stats256'),
                           keep_all=keep_all)
    save(out/'archive.json', record)
    archive = (work/record['directory']).resolve()
    normalized = out/'camodel'
    normalized.mkdir()
    # Archive keeps the original rotated dumps. Concatenation allows parsers to
    # deduplicate rotation overlap by dynamic instruction ID, not file ordering.
    for kind, filename in [('instr_log', 'instr_log'), ('instr_popped_log', 'instr_popped_log'),
                            ('EXU', 'rvec.EXU')]:
        files = [archive/r['file'] for r in record['files'] if r['kind'] == kind]
        if not files or not sum(p.stat().st_size for p in files):
            raise ValueError(f'Missing {kind}: full CAmodel dumps are required; see {out/"archive.json"}')
        with (normalized/f'core0.veccore0.{filename}.dump').open('wb') as stream:
            for path in sorted(files):
                with path.open('rb') as source:
                    shutil.copyfileobj(source, stream)
                stream.write(b'\n')
    save(normalized/'vf_timing.json', vf_timing(normalized))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path)
    p.add_argument('--cann-home', default=os.environ.get('CANN_HOME'))
    p.add_argument('--full-simulator-home', default=os.environ.get('FULL_SIMULATOR_HOME', ''))
    p.add_argument('--timeout', type=float, default=0, help='Seconds; 0 means unlimited')
    p.add_argument('--window', type=int, default=10)
    p.add_argument('--compile-only', action='store_true')
    p.add_argument('--plot-only', action='store_true', help='Validate and replot an existing --output')
    p.add_argument('--keep-all-dumps', action='store_true')
    args = p.parse_args()
    if args.compile_only and args.plot_only:
        p.error('--compile-only and --plot-only are mutually exclusive')
    if not math.isfinite(args.timeout) or args.timeout < 0 or args.window < 1:
        p.error('Invalid timeout/window')
    if args.plot_only and not args.output:
        p.error('--plot-only requires --output')
    if not args.compile_only and importlib.util.find_spec('matplotlib') is None:
        p.error('Install matplotlib in this Python environment: python -m pip install matplotlib')
    verify_fixture()
    out = (args.output or ROOT/'results'/('dv121_softmax_ipc_'+time.strftime('%Y%m%d_%H%M%S'))).resolve()
    work = out/'work'
    if not args.plot_only:
        if not args.cann_home or not Path(args.cann_home).is_dir():
            p.error('Set CANN_HOME to the compiler toolkit directory')
        out.mkdir(parents=True, exist_ok=False)
        work.mkdir()
        inputs = out/'inputs'
        prepare_input(inputs)
        shutil.copy2(SOURCE, out/SOURCE.name)
        shutil.copytree(PREDICTION, out/'prediction')
        env = dict(os.environ, CANN_HOME=str(Path(args.cann_home).resolve()),
                   FULL_SIMULATOR_HOME=args.full_simulator_home, SOC_VERSION='Ascend910_9691',
                   NPU_TYPE='Ascend910_9691', CORE_ARCH='dav-920r1-vec', CORE_SIM_DIR='dav_9201',
                   ACL_DEVICE_ID='0', MB_GUARD_ENABLE='1', MB_INPUT_DIR=str(inputs), CCEC_EXTRA_FLAGS=FLAGS)
        if args.compile_only:
            cmd = [sys.executable, '-m', 'benchmarks.a6.compile_probe', '--kernel', str(out/SOURCE.name),
                   '--output', str(work), '--cann-home', env['CANN_HOME']]
        else:
            cmd = [sys.executable, str(ROOT/'run_test.py'), '--kernel', str(out/SOURCE.name),
                   '--output', str(work), '--cann-home', env['CANN_HOME'], '--soc-version', 'Ascend910_9691',
                   '--core-arch', 'dav-920r1-vec', '--core-sim-dir', 'dav_9201', '--device-id', '0',
                   '--block-dim', '1', '--local-memory-size', '0', '--golden', 'none']
        save(out/'command.json', dict(command=cmd, compiler_flags=FLAGS,
             replaced_environment_flags=os.environ.get('CCEC_EXTRA_FLAGS', ''),
             cann_home=env['CANN_HOME'], full_simulator_home=args.full_simulator_home, timeout=args.timeout))
        print(f'OUTPUT={out}\nCompiler flags fixed to {FLAGS}\nRunning; details: {work/"console.log"}', flush=True)
        code = run_command(cmd, work/'console.log', args.timeout, env)
        save(out/'execution.json', dict(returncode=code, compiled_only=args.compile_only))
        if code:
            raise RuntimeError(f'Compiler/model failed ({code}); see {work/"console.log"}; no IPC plotted')
        if args.compile_only:
            print('Compile-only completed; CAmodel and numerical validation not performed.')
            return
        collect_logs(work, out, args.keep_all_dumps)
    checked = check_output(work/'run')
    save(out/'validation.json', checked)
    if not checked['passed']:
        raise ValueError(f'Golden/guard validation failed; see {out/"validation.json"}')
    plot = out/('ipc' if not args.plot_only else 'ipc_replot_'+time.strftime('%Y%m%d_%H%M%S'))
    subprocess.run([sys.executable, str(ROOT/'plot_softmax_prediction_ipc.py'),
                    '--prediction', str(out/'prediction'), '--camodel', str(out/'camodel'),
                    '--output', str(plot), '--soc', 'DV121', '--window', str(args.window)], check=True)
    print(f'PASS: golden and guards. PNG: {plot/"ipc_comparison.png"}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f'[ERROR] {error}', file=sys.stderr)
        sys.exit(1)
