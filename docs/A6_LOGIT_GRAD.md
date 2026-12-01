# DV121 / A6 Logit Grad unroll sweep

## One-command run

From the repository root, configure the compiler toolkit and full-log simulator:

```bash
export CANN_HOME=/absolute/path/to/compiler/cann
export FULL_SIMULATOR_HOME=/absolute/path/to/debug/cann/tools/simulator
source ./set_env.sh
python run_a6_logit_grad.py --output results/a6_logit_grad_run1
```

This runs **u1, u3, u4, u5, u6, u8**, sequentially, on Ascend910_9691,
`dav-920r1-vec`, `dav_9201`, device 0, blockDim 1. It directly launches the native
runner with CAmodel libraries, not msprof. No external HTML/VFSim files are needed.
The existing runner supports different compiler and simulator packages.

Default per-case timeout is **0 (unlimited)**. Use `--timeout 3600` to limit each
case, including compilation, to 3600 seconds. Output must be a new directory.
Failure of one case does not prevent the batch runner from trying the others.

## Exact sources

These are the report's **original** Logit Grad kernels, not software optimization
candidates. The VF is preserved; headers and GM/UB wrapper were migrated to A6
NDDMA/scatter by the existing report importer.

| Unroll | CCE path relative to repository root |
|---|---|
| u1 | `op_kernel/a6_spill_operators/logit-u1_original/kernel.cce` |
| u3 | `op_kernel/a6_spill_operators/logit-u3_original/kernel.cce` |
| u4 | `op_kernel/a6_spill_operators/logit-u4_original/kernel.cce` |
| u5 | `op_kernel/a6_spill_operators/logit-u5_original/kernel.cce` |
| u6 | `op_kernel/a6_spill_operators/logit-u6_original/kernel.cce` |
| u8 | `op_kernel/a6_spill_operators/logit-u8_original/kernel.cce` |

Each directory contains `original.cce` and `input_input.bin` as well. Origin paths
and hashes are recorded in `op_kernel/a6_spill_operators/manifest.json`.
All six were checked against `spill_candidate_alignment_standalone.html`'s
embedded file index on 2026-12-01. Inputs are identical across unroll variants:
1024 FP32 x values followed by 1024 FP32 dy values, 8192 bytes total. Output is
1024 FP32 dx values (4096 bytes). Shape/workload does not grow with unroll.

Per-case manifest compiler flags include `-mllvm -cce-aicore-vec-misched=0`.
This entry point clears inherited `CCEC_EXTRA_FLAGS` to avoid accidental changes
from previous experiments. Other compile settings follow `run_test.py`.

## Results and timing

```text
results/a6_logit_grad_run1/
  logit_grad_summary.csv        # unroll, status, vf_cycles, vf_count, golden_passed
  logit_grad_summary.json       # per-VF timing, golden, errors, dump paths
  summary.json                 # underlying batch execution records
  manifest.json                # source and input provenance
  _work/logit-u1_original/
    debug.log                  # environment, compiler/link commands
    model.log                  # model's raw output
    console.log
    build/                     # compiled binary
    run/output_output.bin
    result.json
  dumps/logit/logit-u1_original/.../
  ...                          # other unroll variants
```

Timing is **VF completion cycle minus VF PUSHQ start cycle** in core0.veccore0,
paired by dynamic ID and PC. It excludes host startup and outer GM/UB transfers.
For multiple VF launches, `vf_cycles` sums their individual durations;
JSON also records the full first-start/last-end span and each VF. No assumed
frequency conversion to nanoseconds is made. Missing or unmatched events fail
the measurement; they are not reported as zero cycles.

Only the six core0.veccore0 dump classes (instr_popped_log, instr_log, EXU, IDU,
ISU, OOO) are retained by default, following the existing batch runner's policy.
Use `--keep-all-dumps` for troubleshooting. Temporary model output can still be
large during execution; no directories outside this new run are cleaned.

Independent golden: epsilon=0, `dx = dy / (x*(1-x))` for x in [0,1], zero outside
the interval, NaN for NaN x. Infinity sign and NaNs are checked explicitly;
finite results use atol=1e-5 and rtol=2e-4. GM guards and input integrity must pass.
An invalid result is marked `validation_failed` even if timing was available.
Finite maximum error alone is not the pass criterion.

## Optional commands

```bash
# Run only selected variants.
python run_a6_logit_grad.py --unrolls 1 8 --output results/logit_u1_u8

# Compilation only, without claiming simulation or numerical success.
python run_a6_logit_grad.py --compile-only --output results/logit_compile

# Rebuild timing/golden summaries without another model run (also for partial runs).
python run_a6_logit_grad.py --analyze-only --output results/a6_logit_grad_run1
```

When analyzing a subset run, pass its same `--unrolls` selection. After interruption,
finished cases can be analyzed and remaining cases run into a separate output.
No automatic resume overwrites earlier results.

Local verification: all six kernels compiled with the available CANN compiler;
the independent golden passed all six historical report outputs. This is not a
new DV121 CAmodel run; DV121 timings must come from the remote execution.
