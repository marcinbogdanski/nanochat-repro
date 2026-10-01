# CUDA Graphs for training

`scripts.base_train --cuda-graphs` captures a compiled forward/backward
microbatch and replays it during gradient accumulation. It requires CUDA,
fixed input shapes, a dense model, BF16/FP32 computation, and metrics disabled.
Use `--fp8=false`; FP8 and deterministic mode are not supported by this path.

The optimizer, learning-rate/momentum/weight-decay schedules, communication,
data loading, evaluation, logging, and checkpointing run normally outside the
graph. FP32 training weights are retained: inference weight preparation does
not apply to training. Capture happens after loading any resume checkpoint.

## Implementation and pitfalls

`nanorepro/training_graph.py` owns fixed input/target buffers and captures one
loss computation and backward pass, with the usual `1 / grad_accum` scaling.
It warms on a side stream without updating weights or advancing the loader,
preserves RNG state, and clears warmup gradients. Each replay copies the next
batch into static storage and accumulates into persistent gradient buffers.
The returned loss scalar is overwritten by the next replay, so the training
loop accumulates it immediately.

Two integration details are essential:

- **Optimizer views:** distributed AdamW's parameter slices must be detached
  storage views. A differentiable slice retained from optimizer construction
  keeps an autograd accumulation node on the setup stream, which conflicts
  with backward capture on a side stream. Detaching preserves shared storage
  and optimizer updates while removing the unnecessary autograd connection.
- **Pinned input buffers:** the loader reuses pinned CPU storage for async
  transfers. Fast graph replay lets the CPU reach another fetch before the
  preceding transfer consumes that storage. The graph path records a CUDA
  event after each batch transfer and waits for that event before fetching
  again. Waiting only for the input copy preserves the lifetime of the CPU
  buffer without synchronizing the entire current forward/backward pass.

Gradients must retain their storage: graph training calls
`optimizer.zero_grad(set_to_none=False)`. Distributed Muon's existing gradient
views are preserved. Replacing `.grad` after capture is rejected explicitly.
Changing weights/device/layout or loading optimizer state into a running graph
is unsupported; rebuild the graph, as checkpoint resume already does.

## Correctness checks

```bash
CUDA_VISIBLE_DEVICES=0 uv run python -m unittest dev.tests.test_training_graph
CUDA_VISIBLE_DEVICES=0,1 uv run python -m dev.tests.smoke_training_graphs
```

The unit tests check accumulation across changing batches, multiple updates,
changing learning rates and momentum, restored model/optimizer state, and
distributed AdamW storage views. The real-data smoke test trains d4 across two
GPUs, evaluates, saves model/optimizer checkpoints, and resumes from step 3.
It compares ordinary training, captured training, and resumed captured training.
It prints the isolated artifact directory and leaves existing runs unchanged.

## Measure complete training steps

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run python -m dev.benchmark_training_graphs \
    --run-prefix=d20-graphs-experiment
```

Each mode starts from the same seed, optimizer initialization, and real-data
loader position. Defaults match the historical d20 shape: BF16, FlashAttention,
device batch 8, sequence length 2048, and 16 accumulation microbatches on four
GPUs (1,048,576 tokens per optimizer step). The script retains normal schedules.
It measures 20 steps and excludes the first four, reporting the slowest rank
for each step. Evaluation, sampling, and checkpoint writes are disabled during
these throughput runs. Warmup/compilation/capture are excluded from steady
step time; input copies, loss reduction, optimizer work, and communication
are included. Run metadata and a `benchmark.json` are saved alongside each log.

Compare reserved as well as allocated memory. Captured temporary buffers stay
in a private graph pool between replays; a low reported allocated peak during
replay does not mean those buffers stopped occupying GPU memory.

Keep GPU clocks, attention implementation, precision, and batch settings fixed.
Repeat paired runs before interpreting a small improvement. The historical
FA3 results in `LOG.md` are context; current comparisons use the current FA2
backend consistently. A small model can show launch-overhead savings that do
not carry over to d20.

Backward-overlap integration is a separate phase, gated on a repeatable greater
than 2% reduction in complete d20 step time without overlap. The initial
implementation rejects combining the two flags: Python readiness hooks and
communication handles cannot simply be put inside a replayed graph.

## D20 result, 2026-10-01

Four RTX 3090s on x399, 1500 MHz SM clocks, 350 W limits, PyTorch 2.9.1+cu128.
Both unmodified baselines used commit `7559541`; capture used `e3cce6c`.
The configuration and timing boundaries were those described above. Each row
is one fresh 20-step run; the median uses steps 4 through 19, slowest rank per step.

| Configuration | Median step | Tokens/s | Step-time reduction vs default |
| --- | ---: | ---: | ---: |
| Default, no overlap | 16.003 s | 65,523 | — |
| CUDA Graph forward/backward, no overlap | 15.983 s | 65,605 | 0.12% |
| Existing backward overlap | 15.514 s | 67,587 | 3.05% |

The graph run completed normally, including changing optimizer schedules.
Rank 0's compile/warmup/capture setup took 38.86 seconds with existing compiler
caches. Final losses were 5.999675 (default), 6.000048 (graphs), and 6.000247
(overlap); BF16/FlashAttention runs are not promised to be bitwise identical.

The observed 0.12% reduction is too small to treat as a useful improvement and
is far below the >2% gate. Phase 2 (graphs combined with overlap) was therefore
not attempted. This conclusion concerns this forward/backward capture and d20
configuration; it is not a ceiling on possible optimizer/communication capture
or a claim about smaller models.

The graph run's allocated-memory peak was only 6.485 GiB versus 22.613 GiB in
the baselines, but graph-private buffers were still reserved. `nvidia-smi`
samples showed 23,670 MiB per GPU with graphs and 23,640 MiB with overlap.
The apparent allocation drop is not a physical-memory saving. Reserved-memory
logging was added after these measurements to make this distinction visible.

Full per-step timings and provenance are saved in
[the result JSON](results/training_graphs_d20_20261001.json).
