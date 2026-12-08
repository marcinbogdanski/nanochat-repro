# Pretrain Benchmarks

Assess pretrain tok/s on variety of GPUs. Useful to judge rental price vs tok/s on various node types.

## Method and definitions

Setup:

- Sequence length: **2,048 tokens**. Global batch: **524,288 for d12**, **1,048,576 for d18, d20 and d24**.
- Global batch stayed fixed while device microbatch and gradient accumulation changed.
- Tokenizer: default, **32,768-token vocabulary** and **9 special tokens**.
- Measurement: 30 training steps; timings use steps **5–29** (25 measured updates).
- Selected attempts completed with finite losses. These are not full training or convergence comparisons.
- **tok/s** is aggregate throughput across all GPUs: measured tokens divided by measured time.
- **Mean step** is the mean time per complete optimizer update, including gradient accumulation.
- **Max MB** is the largest successfully tested micro batch, higher values exceed GPU memory and result in OOM
- **Best MB** is the micro batch at which highest throughput was achieved, almost always it is the same as max micro batch.
- **Peak VRAM/GPU** is peak PyTorch allocated memory over the winning attempt, including warmup, taking the maximum across GPUs and pooled repeats.
- Sweep coverage differs: some searches stop at the largest micro batch fit; broader sweeps tested several working MBs. B200/B300 d24 measured both the largest fitting microbatch and half that size.

Notes on rental rigs:

- GPU power limits per GPU were at device-reported defaults in all cases
  + **4090 450 W, 5080 360 W, 5090 575 W, PRO 6000 600 W, H100/H200 700 W, B200 1,000 W and B300 1,100 W**.
- No thermal slowdown flags were observed on rental GPUs. Power-cap flags occurred at the configured default limits.

Notes on local 4x3090 rig:

- 4x3090 sweeps ran on X399 with a Threadripper 2950X. GPU0-3 used PCIe 3.0 x8/x16/x8/x16 under load, which may have limited multi-GPU throughput.
- "Unlocked" 3090 means GPU-Unlock enabled: https://github.com/zagitta/gpu-unlock git commit `af28cbbfd3d922a659227ecfb7369adfd924cf03`
- both stock and unlocked runs retained the **350 W** power limit.
- Occasional software thermal slowdown flags were observed only in 4x3090 runs. Sampled temperatures were ok and did not explain the flags; their throughput impact was not isolated.

Observations:

- Stock 4x3090 exceeded 1x5090 BF16 throughput by 12.1%, 27.4%, 28.1% and 33.4% for d12, d18, d20 and d24 respectively.
- Unlocked 4x3090 exceeded 1x5090 BF16 throughput by 50.1%, 80.6%, 82.2% and 89.2% for d12, d18, d20 and d24 respectively.
- The largest working MB was not always fastest. PRO 6000 FP8 won at MB16 versus max64 on d12, MB8 versus max32 on d18, and MB16 versus max32 on d20.
- FP8 did not universally beat BF16: B200/B300 d12 were faster in BF16 in these measurements.
- RTX 5080 could not fit d24 in either precision, even at MB1, under this benchmark configuration.


## d12 - 524,288 tokens/update

| GPU configuration           | Precision | FA  |     tok/s | Mean step (s) | Best MB | Max MB | Peak VRAM/GPU (GiB) |
| --------------------------- | --------- | --- | --------: | ------------: | ------: | -----: | ------------------: |
| 1x RTX 3090 stock           | BF16      | FA2 |    77,209 |        6.7905 |      16 |     16 |               15.49 |
| 1x RTX 3090 unlocked        | BF16      | FA2 |   112,707 |        4.6518 |      16 |     16 |               15.49 |
| 4x RTX 3090 stock           | BF16      | FA2 |   242,090 |        2.1657 |      16 |     16 |               14.73 |
| 4x RTX 3090 unlocked        | BF16      | FA2 |   324,279 |        1.6168 |      16 |     16 |               14.73 |
| 1x RTX 5080                 | BF16      | FA2 |   110,643 |        4.7385 |       8 |      8 |                9.20 |
| 1x RTX 5080                 | FP8       | FA2 |   141,973 |        3.6929 |       8 |      8 |               10.45 |
| 1x RTX 5090                 | BF16      | FA2 |   216,037 |        2.4268 |      32 |     32 |               28.07 |
| 1x RTX 5090                 | FP8       | FA2 |   261,878 |        2.0020 |      16 |     16 |               18.24 |
| 1x RTX PRO 6000 Workstation | BF16      | FA2 |   313,708 |        1.6713 |      64 |     64 |               53.23 |
| 1x RTX PRO 6000 Workstation | FP8       | FA2 |   331,907 |        1.5796 |      16 |     64 |               18.24 |
| 1x RTX 4090                 | BF16      | FA2 |   147,765 |        3.5481 |      16 |     16 |               15.49 |
| 1x RTX 4090                 | FP8       | FA2 |   158,040 |        3.3174 |      16 |     16 |               18.24 |
| 8x H100 SXM                 | BF16      | FA3 | 4,103,553 |        0.1278 |      32 |     32 |               26.88 |
| 8x H100 SXM                 | FP8       | FA3 | 4,137,129 |        0.1267 |      32 |     32 |               32.63 |
| 8x H200 SXM                 | BF16      | FA3 | 4,340,143 |        0.1208 |      32 |     32 |               26.88 |
| 8x H200 SXM                 | FP8       | FA3 | 4,457,603 |        0.1176 |      32 |     32 |               32.63 |
| 8x B200 SXM                 | BF16      | FA4 | 6,860,369 |        0.0764 |      32 |     32 |               26.84 |
| 8x B200 SXM                 | FP8       | FA4 | 6,685,059 |        0.0784 |      32 |     32 |               32.59 |
| 8x B300 SXM                 | BF16      | FA4 | 7,296,320 |        0.0719 |      32 |     32 |               26.84 |
| 8x B300 SXM                 | FP8       | FA4 | 6,356,197 |        0.0825 |      32 |     32 |               32.59 |

## d18 - 1,048,576 tokens/update

| GPU configuration           | Precision | FA  |     tok/s | Mean step (s) | Best MB | Max MB | Peak VRAM/GPU (GiB) |
| --------------------------- | --------- | --- | --------: | ------------: | ------: | -----: | ------------------: |
| 1x RTX 3090 stock           | BF16      | FA2 |    28,017 |       37.4258 |       8 |      8 |               20.12 |
| 1x RTX 3090 unlocked        | BF16      | FA2 |    41,680 |       25.1576 |       8 |      8 |               20.12 |
| 4x RTX 3090 stock           | BF16      | FA2 |    97,523 |       10.7520 |       8 |      8 |               18.44 |
| 4x RTX 3090 unlocked        | BF16      | FA2 |   138,249 |        7.5847 |       8 |      8 |               18.44 |
| 1x RTX 5080                 | BF16      | FA2 |    40,187 |       26.0925 |       4 |      4 |               13.70 |
| 1x RTX 5080                 | FP8       | FA2 |    56,709 |       18.4906 |       4 |      4 |               12.85 |
| 1x RTX 5090                 | BF16      | FA2 |    76,555 |       13.6970 |       8 |      8 |               20.12 |
| 1x RTX 5090                 | FP8       | FA2 |   108,071 |        9.7027 |       8 |      8 |               19.09 |
| 1x RTX PRO 6000 Workstation | BF16      | FA2 |   116,453 |        9.0043 |      32 |     32 |               58.67 |
| 1x RTX PRO 6000 Workstation | FP8       | FA2 |   139,720 |        7.5048 |       8 |     32 |               19.09 |
| 1x RTX 4090                 | BF16      | FA2 |    52,940 |       19.8068 |       8 |      8 |               20.12 |
| 1x RTX 4090                 | FP8       | FA2 |    68,476 |       15.3130 |       8 |      8 |               19.09 |
| 8x H100 SXM                 | BF16      | FA3 | 1,621,340 |        0.6467 |      32 |     32 |               56.91 |
| 8x H100 SXM                 | FP8       | FA3 | 1,869,940 |        0.5608 |      32 |     32 |               54.81 |
| 8x H200 SXM                 | BF16      | FA3 | 1,719,708 |        0.6097 |      64 |     64 |              107.46 |
| 8x H200 SXM                 | FP8       | FA3 | 2,016,575 |        0.5200 |      64 |     64 |              103.93 |
| 8x B200 SXM                 | BF16      | FA4 | 2,973,798 |        0.3526 |      64 |     64 |              107.41 |
| 8x B200 SXM                 | FP8       | FA4 | 3,096,190 |        0.3387 |      64 |     64 |              103.88 |
| 8x B300 SXM                 | BF16      | FA4 | 3,151,931 |        0.3327 |      64 |     64 |              107.41 |
| 8x B300 SXM                 | FP8       | FA4 | 3,114,728 |        0.3367 |      64 |     64 |              103.88 |

## d20 - 1,048,576 tokens/update

| GPU configuration           | Precision | FA  |     tok/s | Mean step (s) | Best MB | Max MB | Peak VRAM/GPU (GiB) |
| --------------------------- | --------- | --- | --------: | ------------: | ------: | -----: | ------------------: |
| 1x RTX 3090 stock           | BF16      | FA2 |    21,213 |       49.4297 |       4 |      4 |               17.17 |
| 1x RTX 3090 unlocked        | BF16      | FA2 |    30,937 |       33.8934 |       4 |      4 |               17.17 |
| 4x RTX 3090 stock           | BF16      | FA2 |    76,735 |       13.6650 |       8 |      8 |               22.61 |
| 4x RTX 3090 unlocked        | BF16      | FA2 |   109,158 |        9.6061 |       8 |      8 |               22.61 |
| 1x RTX 5080                 | BF16      | FA2 |    28,129 |       37.2777 |       2 |      2 |               13.27 |
| 1x RTX 5080                 | FP8       | FA2 |    39,446 |       26.5823 |       2 |      2 |               12.10 |
| 1x RTX 5090                 | BF16      | FA2 |    59,914 |       17.5014 |       8 |      8 |               24.98 |
| 1x RTX 5090                 | FP8       | FA2 |    82,255 |       12.7478 |       8 |      8 |               22.95 |
| 1x RTX PRO 6000 Workstation | BF16      | FA2 |    92,975 |       11.2780 |      32 |     32 |               71.82 |
| 1x RTX PRO 6000 Workstation | FP8       | FA2 |   107,035 |        9.7966 |      16 |     32 |               37.43 |
| 1x RTX 4090                 | BF16      | FA2 |    39,566 |       26.5017 |       4 |      4 |               17.17 |
| 1x RTX 4090                 | FP8       | FA2 |    51,279 |       20.4486 |       4 |      4 |               15.72 |
| 8x H100 SXM                 | BF16      | FA3 | 1,280,385 |        0.8190 |      32 |     32 |               69.35 |
| 8x H100 SXM                 | FP8       | FA3 | 1,517,728 |        0.6909 |      32 |     32 |               63.90 |
| 8x H200 SXM                 | BF16      | FA3 | 1,345,837 |        0.7791 |      64 |     64 |              130.79 |
| 8x H200 SXM                 | FP8       | FA3 | 1,619,118 |        0.6476 |      64 |     64 |              120.81 |
| 8x B200 SXM                 | BF16      | FA4 | 2,321,805 |        0.4516 |      64 |     64 |              130.74 |
| 8x B200 SXM                 | FP8       | FA4 | 2,506,602 |        0.4183 |      64 |     64 |              120.73 |
| 8x B300 SXM                 | BF16      | FA4 | 2,465,750 |        0.4253 |      64 |     64 |              130.74 |
| 8x B300 SXM                 | FP8       | FA4 | 2,522,398 |        0.4157 |      64 |     64 |              120.73 |

## d24 - 1,048,576 tokens/update

| GPU configuration           | Precision | FA  |     tok/s | Mean step (s) | Best MB | Max MB | Peak VRAM/GPU (GiB) |
| --------------------------- | --------- | --- | --------: | ------------: | ------: | -----: | ------------------: |
| 1x RTX 3090 stock           | BF16      | FA2 |    11,451 |       91.5678 |       2 |      2 |               20.20 |
| 1x RTX 3090 unlocked        | BF16      | FA2 |    16,711 |       62.7482 |       2 |      2 |               20.20 |
| 4x RTX 3090 stock           | BF16      | FA2 |    45,336 |       23.1289 |       4 |      4 |               22.04 |
| 4x RTX 3090 unlocked        | BF16      | FA2 |    64,285 |       16.3113 |       4 |      4 |               22.04 |
| 1x RTX 5080                 | BF16      | FA2 |         - |             - |       - |      - |          OOM at MB1 |
| 1x RTX 5080                 | FP8       | FA2 |         - |             - |       - |      - |          OOM at MB1 |
| 1x RTX 5090                 | BF16      | FA2 |    33,977 |       30.8615 |       4 |      4 |               25.70 |
| 1x RTX 5090                 | FP8       | FA2 |    51,083 |       20.5270 |       4 |      4 |               22.77 |
| 1x RTX PRO 6000 Workstation | BF16      | FA2 |    56,932 |       18.4180 |      16 |     16 |               58.72 |
| 1x RTX PRO 6000 Workstation | FP8       | FA2 |    73,887 |       14.1916 |      32 |     32 |               89.49 |
| 1x RTX 4090                 | BF16      | FA2 |    22,709 |       46.1750 |       2 |      2 |               20.20 |
| 1x RTX 4090                 | FP8       | FA2 |    29,881 |       35.0915 |       2 |      2 |               18.01 |
| 8x H100 SXM                 | BF16      | FA3 |   811,701 |        1.2918 |      16 |     16 |               54.27 |
| 8x H100 SXM                 | FP8       | FA3 |   970,966 |        1.0799 |      16 |     16 |               46.91 |
| 8x H200 SXM                 | BF16      | FA3 |   864,633 |        1.2127 |      32 |     32 |               98.30 |
| 8x H200 SXM                 | FP8       | FA3 | 1,053,338 |        0.9955 |      32 |     32 |               85.03 |
| 8x B200 SXM                 | BF16      | FA4 | 1,533,143 |        0.6839 |      32 |     32 |               98.25 |
| 8x B200 SXM                 | FP8       | FA4 | 1,731,221 |        0.6057 |      64 |     64 |              159.94 |
| 8x B300 SXM                 | BF16      | FA4 | 1,642,200 |        0.6385 |      64 |     64 |              184.90 |
| 8x B300 SXM                 | FP8       | FA4 | 1,750,859 |        0.5989 |      64 |     64 |              159.83 |

## Source and runtime provenance

Consumer GPUs (RTX 3090, RTX 4090, RTX 5080, RTX 5090, RTX PRO 6000 Blackwell Workstation):
- **Base git commit:** `329fe2366405b24cad1f70791b08289955803bbb`
- **Runtime:** PyTorch **2.9.1+cu128**, Triton **3.5.1** for tests
- **FA2** selection, 4090 FP8 required ptxas override
- **4090 BF16:** used FA2 and bundled ptxas **12.8.93** on clean main
- **4090 FP8:** used FA2 and ptxas **13.3.73** via `TRITON_PTXAS_PATH=/root/benchmark/ptxas-13.3/nvidia/cu13/bin/ptxas`
  + ptxas override reason: ptxas 12.8.93 produced nonfinite FP8 losses; the 13.3.73 rerun completed with finite losses

Hopper Nodes (8xH100 SXM, 8xH200 SXM):
- **Base git commit:** `329fe2366405b24cad1f70791b08289955803bbb`
- **Runtime:** PyTorch **2.9.1+cu128**, Triton **3.5.1** for tests
- **FA3**, revision `de87b9b5af06dd9984df595bef90b2eba44b181a`, on clean main without a ptxas override

Blackwell Nodes (8xB200 SXM, 8xB300 SXM):
- B300 git commit: `22c407c6aad10123529257fe329ac78fd3e73932`
- B200 git commit: `547209a2b2e79b332d665093b3b194eb6d6d4be5`
- **FA4** adapter; official `flash-attn-4[cu13]==4.0.0b42` with CUTLASS DSL **4.9.0**
  + `cu13` for compatibility with CUDA 13 that was present on host. PyTorch remained on **cu128**
  + `4.0.0b42` was most recent version at the time of test
  + the FA4 `cu13` extra did not switch PyTorch to CUDA 13.
- Both precisions used `TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas`, version **13.0.88**, which was already present on the host
  + B300’s bundled assembler rejected sm_103a; the installed ptxas 13.0.88 resolved this. B200 passed default-assembler smoke tests but retained the same override for comparability.

