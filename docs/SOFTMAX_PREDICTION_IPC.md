# Softmax VFSim / CAmodel IPC comparison

## DV100 (A5) first comparison

The 2026-11-27 comparison uses the **stats256 FP32 8 x 1024** three-loop
softmax for all curves, not a mixture of compact and 256-byte statistics layouts.

| Curve | Synchronization | VF cycles |
|---|---|---:|
| Blue: VFSim global | Two original global membars retained | 673 |
| Green: VFSim local | Membars removed, range-overlap dependency model | 546 |
| Orange dashed: CAmodel | Original global membars retained | 667 |

CAmodel is not a measurement of the optimized variant. Its independent golden
check passed all 8192 FP32 output elements. No new CAmodel run is required for
this plot; it reads the existing validated run.

## Measurement definition

- Completion IPC, not issue IPC and not the number of instructions in flight.
- VFSim: `done_by_cycle.json`, COMPUTE class with V-prefixed opcode.
- CAmodel: RV_V-prefixed instructions routed to EXU, matched by dynamic ID and
  opcode to `instr_log.dump` completion events.
- Excludes loads/stores, predicate setup, loops, barriers, and scalar instructions.
- All three opcode histograms must match exactly (537 instructions for this A5 case).
- Cycle zero is VF entry: VFSim retains its native zero-based cycles; CAmodel
  subtracts `first_vf_start` (2622). No time stretching or first-completion alignment.
- IPC at cycle t is completions in [t-window+1, t] divided by window; default 10.
- Display extends to the longest VF duration plus one window of zeros. Padding
  is not included in duration or average IPC. Average is instruction count / VF duration.

## Reproduce

Requires Python with matplotlib. From the repository root, set DATA to the
directory containing the published `vfsim/` and `camodel_a5/` results:

```bash
DATA=/path/to/softmax_stats256_20261127
python plot_softmax_prediction_ipc.py \
  --prediction "$DATA/vfsim/a5_fp32/stats256" \
  --camodel "$DATA/camodel_a5/stats256/attempt_01" \
  --output results/dv100_softmax_prediction_ipc --soc DV100 --window 10
```

Output directory must be new. Outputs: `ipc_comparison.png`, `.svg`,
`ipc_by_cycle.csv` and `summary.json` (input paths, hashes, alignment, counts).
The script rejects incomplete EXU/completion matching or different opcode counts.
It currently expects one VF and non-rotated standard dump filenames.

## DV121 (A6) remote run

Use `run_dv121_softmax_ipc.py`. See [DV121_SOFTMAX_IPC.md](DV121_SOFTMAX_IPC.md)
for separate compiler/simulator configuration, one-command execution and replotting.
The bundled CCE and VFSim snapshot use the same stats256 FP32 layout; they are not
the older FP16 softmax benchmark suite. A6 opcode counts are checked independently.
