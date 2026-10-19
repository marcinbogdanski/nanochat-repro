# M4 Air inference measurements and recovery notes

Recorded on 2026-10-17; preserved from `~/Projects/Temp` on 2026-10-20.
The JSON and server logs are unchanged copies, with SHA-256 checksums and
original filenames in [manifest.json](manifest.json). These are measurements
of one machine and checkpoint, not guarantees for other hardware or models.

Environment: M4 MacBook Air with 24 GiB unified memory, macOS 26.6.2,
PyTorch 2.9.1, Python 3.12.13. Model: d24 SFT step 478, BF16 inference,
FP32 MPS attention, CPU KV-cache position bookkeeping on the optimized branch.
The checkpoint and tokenizer remain external artifacts in the nanorepro cache.

## Short-prompt comparison

Prompt: `Tell me about yourself` (8 tokens including conversation framing).
Temperature 0.6, top-k 50, seed 42, maximum output 512 tokens. Every run
generated the same 252 tokens, including the assistant-end token. All four
rounds have the same token SHA-256:
`4eb10efb51ee93e9a03c77eaea5d02c6ab4520e522379db72add4d579b6591da`.

| Checkout | Commit | Median tokens/s | Median first token | Median elapsed |
| --- | --- | ---: | ---: | ---: |
| `main-mps-minimal` | `972e4740116804543164c751b3806f82abfbca4b` | 9.586 | 110.28 ms | 26.320 s |
| `inference-mps-support` | `f3ececac70a59ed7ccbc41df709750019896adc7` | 35.878 | 27.25 ms | 7.078 s |

The optimized branch was 3.743 times faster by median request throughput.
Ranges were 8.09–11.22 and 30.84–39.07 tokens/s respectively. Order was ABBA:
minimal, optimized, optimized, minimal. Each fresh process had one excluded
warmup and three measured requests, giving six measurements per branch.
These were the actual web application's lifespan/model setup and engine, but
generation was called directly, without HTTP. Attention checks against FP32
and repeated-token equality checks passed. See [summary](short-prompt/summary.json)
and `short-prompt/round-{1,2,3,4}.json` for raw results and environment metadata.

The minimal branch starts from main `7559541`; it contains only CUDA-import
guarding, automatic MPS selection, and the FP32 attention workaround. The
optimized branch has a different base plus inference preconversion and CPU
position bookkeeping. This is a comparison of the two complete checkouts,
not a controlled attribution of the entire speedup to one code change.

The reusable runner is [benchmark_web_short.py](../../benchmark_web_short.py).
Run it using the target checkout's environment, once per fresh process:

```bash
uv run python -m dev.benchmark_web_short --output /tmp/d24-short-round-1.json
```

For old checkouts that don't contain the runner, invoke this saved script by
absolute path with that checkout's Python and `--repo /path/to/checkout`.
Use separate checkouts to compare branches while a server is running. Do not
switch the serving checkout under it. Repeat in ABBA order and combine the
six individual timed trials per branch, rather than averaging round medians.

## Immediate unloading: memory and HTTP behavior

The code was subsequently committed as `44297e4` (load on demand and unload
after each response). The original raw files don't record a commit ID for
these runs; this association comes from the implementation session.

| Stage | Process physical footprint reported by vmmap |
| --- | ---: |
| Startup, before loading weights | 274.0 M |
| During generation | 9.8 G |
| After first response | 716.3 M |
| After a disconnected stream | 735.3 M |
| After six requests | 737.4 M |
| Peak over the run | 9.9 G |

These are `vmmap` process-footprint readings, not tensor sizes or GPU-only
allocations. Post-unload samples waited three seconds for deferred release
and macOS accounting. The residual footprint includes the live Python/server,
tokenizer and library/driver allocations; its exact breakdown was not measured.

Both APIs, batch and streaming, client disconnect, and retry were exercised.
There were six loads and six unloads. The first request produced the same
252-token answer as the resident benchmark. First visible text took 1.964 s;
full response took 9.277 s. The checkpoint was already in the OS file cache.
The `vmmap` sample taken during generation perturbs elapsed time, so this is
primarily a memory/lifecycle test, not a clean throughput benchmark.

See [results](lazy-memory/results.json) and [server log](lazy-memory/results.log).
The reusable [HTTP memory runner](../../benchmark_web_memory.py) removes the
original hardcoded repository, interpreter, output paths and port:

```bash
uv run python -m dev.benchmark_web_memory \
  --output-dir /tmp/d24-memory-new-run --port 18082
```

It requires macOS, a model checkpoint and tokenizer, creates a new output
directory, refuses an occupied test port, and terminates only the server it
starts. Optional `--repo`, `--python` and `--run` select another checkout,
interpreter or checkpoint run. Both runners load real models; schedule actual
measurements when other GPU workloads are idle. `--help` does not import the
server, load a model or access the GPU. HTTP runs append their synthetic chat
requests to the configured nanorepro conversation log.

## Immediate unloading under system memory pressure

Three HTTP requests, no excluded warmup, same prompt and sampling settings.
Each request reloaded and unloaded the model and produced 252 tokens.

| Trial | First visible text | Decode tokens/s | Total response | Overall tokens/s | Model load (log) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 5.165 s | 33.947 | 12.788 s | 19.706 | 4.04 s |
| 2 | 3.756 s | 34.376 | 11.273 s | 22.354 | 2.73 s |
| 3 | 3.416 s | 34.819 | 10.843 s | 23.241 | 2.42 s |
| Median | 3.756 s | 34.376 | 11.273 s | 22.354 | 2.73 s |

See [results](memory-pressure/results.json) and [server log](memory-pressure/results.log).
No standalone runner for this experiment survived in Temp. The session recorded
system swap growing from about 1.8 to 6.4 GB during the run, but those system
samples are not in these files and do not establish exclusive causation.
Memory pressure was not held constant or reproduced as a controlled workload.

Timing definitions matter:

- The short-prompt benchmark measures first engine token and excludes loading,
  HTTP, SSE decoding and unloading. Request throughput is output tokens divided
  by generation time; decode throughput excludes the first token and prefill.
- HTTP first-text time ends at the first `response.output_text.delta`, not the
  first SSE metadata event. It includes model loading and initial computation.
- In the pressure experiment, decode timing runs from first text to the final
  output-item event, before unload. Overall timing includes loading and unloading.
  It is a different boundary from the direct-engine decode metric.

## d24/d34 memory accounting (calculated, not a d34 execution test)

The session counted parameters on the meta device, without allocating model
weights, using this repository's dense GPT configuration. Assumptions: vocabulary
32768, sequence length 2048, `SSSL` windows, head dimension 128, width `depth * 64`,
full multi-head attention, and value embeddings in half the layers. d24 has
width 1536 and 12 heads; hypothetical d34 has width 2176 and 17 heads. No d34
checkpoint/configuration was found during that investigation.

| Quantity | d24 | d34 |
| --- | ---: | ---: |
| Parameters | 1,384,122,122 | 3,286,633,962 |
| Mixed checkpoint parameter payload | 3.938 GiB | 9.853 GiB |
| Prepared BF16 parameter payload | 2.578 GiB | 6.122 GiB |
| BF16 KV cache, batch 1, 520 positions | 73.125 MiB | 146.758 MiB |
| BF16 KV cache, batch 1, 2048 positions | 288 MiB | 578 MiB |
| BF16 KV cache, batch 1, 4096 positions | 576 MiB | 1156 MiB |

Payload sizes exclude serialization overhead. Embedding and value-embedding
weights start in BF16; large linear weights start in FP32 and are converted by
`prepare_inference`. Small scalar parameters remain FP32. RoPE buffers add about
5 MiB for this sequence length/head dimension. KV bytes are
`2 * layers * positions * width * 2` for K and V in BF16, batch size one.

The current loader first materializes a model with `to_empty` and initializes
it, then loads a separate state dictionary onto the target device and copies
that into the model. Inference preconversion happens afterward. This applies
to CUDA as well as MPS. For d34, two mixed-weight payloads alone are about
19.71 GiB during copying; the initial all-FP32 parameters are about 12.24 GiB
before embedding conversion. Allocator caching can retain released buffers.

The conversation's **22–25 GiB startup peak** and **8–12 GiB total short-context
inference with an improved loader** were planning estimates, not measurements.
Saving BF16 weights alone does not fix a loader that still builds FP32 target
parameters. A future loader could create final-dtype tensors directly and avoid
duplicate full-device copies. No such loader change is included here.

The 6.122 GiB BF16 parameter payload is the same on Mac and CUDA; it is not the
whole process footprint. d24's observed 8–10 GB footprint therefore does not
contradict its 2.578 GiB prepared weights. Temporary buffers, runtime allocations
and allocator caches matter. Do not use these calculations as proof that d34
fits a particular Mac or that a 24 GB GPU can load it with the existing loader.

## Lost-branch recovery provenance

The original `inference-mps-support` work was one additional commit, `c006583`,
on base `e0f934a726d02a2d2620dc02075318f2320ea7b6`. Its original checkout,
`~/Projects/the-nanochat/my-nanochat-mps`, was gone. The recovery on 2026-10-17
reconstructed recorded edits onto the same base as
`f3ececac70a59ed7ccbc41df709750019896adc7`: 8 files, 174 insertions, 24 deletions.
It was not a squash of multiple historical MPS commits. The later unload
feature is a separate commit, `44297e4`.

Source chat: **Set up nanochat inference**, ID
`01a0eefb-273e-7023-9c63-c2954883e18a`, September 29–30, 2026, working directory
`~/Projects/Temp`. Original local transcript:
`~/.codex/sessions/2026/09/29/rollout-2026-09-29T23-03-52-01a0eefb-273e-7023-9c63-c2954883e18a.jsonl`.
Recorded edits were located at JSONL lines 685, 699, 709 and 745 during recovery.
The transcript itself is not copied into the repository.

Historical prototype results in that chat were 21.8 tokens/s with BF16 linear
preconversion, 36.4 with CPU position bookkeeping, and 23.6 after also using
FP32 attention. Reduced-precision MPS attention had inconsistent repeated logits,
so the committed branch retains FP32 attention. There is no flag selecting the
36.4-token/s prototype. The 24.15-token/s, 1024-prompt-token result already in
`dev/INFERENCE.md` was recovered historical documentation, not the October 17
short-prompt experiment. The latter's 35.878 tokens/s still uses FP32 attention;
similar numbers do not imply the same configuration or prompt length.

Checkpoint files copied for the recovery were checksum-verified. Recorded SHA-256:

| Cache-relative file | SHA-256 |
| --- | --- |
| `runs_sft/d24/model_000478.pt` | `3b87b8a7bd35589a8a36940aeaadcab3f6d609920caf4f3aa5ba9dbe059d576f` |
| `runs_sft/d24/meta_000478.json` | `a8d5ce7cf362978cbfd420c37275ae050d9a4971a9b34b9cee5f73ca116a9976` |
| `tokenizer/tokenizer.pkl` | `ae73c5f7a960edc56022dfd46a653df2b9b38d84456e5e9f48eb5e02a60c21c2` |
| `tokenizer/token_bytes.pt` | `0bae8cf2ec0dc77c382412f9eb4ed74681d38f6453b1f378d8251ea32192844d` |

Hardware throughput guesses, hosting-provider prices and cold-start guesses
from the conversation are deliberately not benchmark results in this archive.

## Preservation validation (2026-10-20)

All archived results and logs were compared byte-for-byte with their
Temp originals and checked against the manifest. Summary medians were
recomputed from the raw trials and the four token hashes checked for equality.
The adapted runners passed syntax, import and `--help` checks without importing
PyTorch. Existing-output refusal and occupied-port rejection were exercised.
No new inference benchmark was run: an existing tmux chat server was left
untouched. The archived measurements remain the October 17 observations.
