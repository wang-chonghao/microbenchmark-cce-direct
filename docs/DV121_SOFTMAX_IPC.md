# DV121 softmax one-command IPC comparison

## Contents

- `op_kernel/dv121_softmax_ipc/softmax_fp32_stats256_a6.cce`: unchanged source from
  the validated prediction experiment. FP32 input/output, shape 8x1024,
  three loops, two global membars, 256-byte statistics stride.
- `benchmarks/a6/fixtures/softmax_stats256_fp32/`: bundled VFSim predictions.
  Global membar: 678 cycles. Local address dependencies: 574 cycles.
  Both contain 553 vector compute instructions, including expanded A6 reductions.
- `run_dv121_softmax_ipc.py`: compile, direct CAmodel launch, independent FP64
  softmax golden, GM guard/input-integrity check, log collection, IPC plot.

The CAmodel curve measures the original kernel **with membars**. The local
dependency curve is a VFSim prediction, not a second hardware measurement.
No VFSim installation or original E-drive paths are required on the server.
Paths inside provenance/comparison metadata are historical records, not dependencies.

## Remote Setup

From the repository root, use a Python environment with matplotlib installed:

```bash
python -m pip install matplotlib
export CANN_HOME=/absolute/path/to/compiler/cann
export FULL_SIMULATOR_HOME=/absolute/path/to/debug/cann/tools/simulator
source ./set_env.sh
python run_dv121_softmax_ipc.py --output results/dv121_softmax_run1
```

Replace both package paths. `CANN_HOME` provides the compiler/headers/runtime
toolkit; `FULL_SIMULATOR_HOME` selects the full-log simulator package, using the
repository's existing environment resolution. It can be omitted only when the
compiler toolkit itself has the required simulator and full logs.

The script explicitly uses `Ascend910_9691`, `dav-920r1-vec`, `dav_9201`, device 0,
blockDim 1 and local-memory launch attribute 0. CCE reserves its own UB addresses.
NDDMA loads input; scatter mode 0 / offset type 0 stores output.

To keep compiler settings consistent with the prediction experiment, this script
**replaces** inherited `CCEC_EXTRA_FLAGS` with
`-mllvm -cce-aicore-vec-misched=0`. Original flags are recorded in `command.json`.
Other compilation flags come from `run_test.py`.

Default timeout is **0 (unlimited)**, including compilation and simulation.
An explicit limit in seconds can be set with `--timeout 3600`.
An output directory must be new. Do not reuse another running experiment's output.

## Output

```text
results/dv121_softmax_run1/
  command.json                 # compiler and simulator roots, command, flags
  execution.json               # exit status
  validation.json              # 8192-element FP32 golden + guard check
  inputs/input_input.bin
  softmax_fp32_stats256_a6.cce
  prediction/                  # exact prediction snapshot used
  work/debug.log               # environment, compile/link diagnostics
  work/model.log               # model's own output
  work/console.log             # run_test console output
  work/build/                  # compiled binaries
  work/run/output_output.bin
  dumps/softmax/.../           # six original core0.veccore0 dump classes
  camodel/                    # merged instr, popped and EXU dumps + VF timing
  ipc/ipc_comparison.png
  ipc/ipc_comparison.svg
  ipc/ipc_by_cycle.csv
  ipc/summary.json
```

The six retained classes are instr_popped_log, instr_log, EXU, IDU, ISU and OOO.
Other dump files **inside this new run only** are removed after successful model
exit; use `--keep-all-dumps` to retain them. The model can still produce large
temporary logs while running. Failed model runs are left untouched for debugging.

Plot format matches DV100: blue global membar, green local dependencies, orange
dashed CAmodel; 10-cycle trailing **completion IPC**, aligned at VF start.
Loads/stores and control instructions are excluded. Display padding does not
change VF duration. A full opcode histogram match is required: differences stop
plotting and produce `ipc.histogram_mismatch.json`, never silently drop opcodes.

The independent golden uses the FP32-rounded inputs and FP64 stable softmax,
checking all elements with `atol=1e-7, rtol=1e-4`, plus finite outputs and guard
checks. There is no attention scale factor in this kernel.

## Replot or Compile Only

```bash
# Reuse the completed run; does not launch CAmodel again.
python run_dv121_softmax_ipc.py --output results/dv121_softmax_run1 --plot-only

# Optional kernel compilation check, without simulation or golden validation.
python run_dv121_softmax_ipc.py --compile-only --output results/dv121_compile_check
```

Replot creates a new `ipc_replot_TIMESTAMP/` directory. Missing full dumps,
incomplete/multiple VF launches, opcode mismatches, failed golden or nonzero
model exit prevent a successful comparison. See the saved logs rather than
changing target architecture to bypass those checks.

Local validation covers compilation, plot parsing, bundled-data hashes and golden
logic. Actual DV121 CAmodel execution must be validated on the remote server.
