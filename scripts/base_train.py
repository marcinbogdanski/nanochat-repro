import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # for older PyTorch
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"  # disable gpt.py kernels progress bars
import gc
import time
import math
import torch
import pickle
import argparse
import datasets
datasets.disable_progress_bars()
from nanorepro.gpt import GPTConfig
from nanorepro.dataloader import DataLoader
from nanorepro.core_eval import evaluate_core_metric
from nanorepro.loss_eval import evaluate_bpb
from nanorepro.checkpoint import save_checkpoint, load_checkpoint, create_model, get_latest_checkpoint_step
from nanorepro.fp8 import LinearFP8
from nanorepro.common import get_base_path, ddp_init, collect_provenance, wandb_init, FileLogger
from nanorepro.nsight_trace import is_trace_enabled, record_event  # registers custom ops for profiling
from nanorepro.training_graph import TrainingGraph
BASE_DIR = get_base_path()

@torch.inference_mode()
def generate_test_samples(model, tokenizer, device):
    prompts = [
        "The capital of France is",
        "The chemical symbol of gold is",
        "If yesterday was Friday, then tomorrow will be",
        "The opposite of hot is",
        "The planets of the solar system are:",
        "My favorite color is",
        "If 5*x + 3 = 13, then x is",
    ]
    sample_rng = torch.Generator(device=device)
    sample_rng.manual_seed(42)

    was_training = model.training
    model.eval()
    try:
        bos = tokenizer.encode_single_token('<|bos|>')
        results = []
        for prompt in prompts:
            tokens =  [bos] + tokenizer.encode(prompt)
            idx = torch.tensor(tokens, dtype=torch.long, device=device)
            idx = idx.unsqueeze(0)  # B,T
            idx = model.generate(idx, max_new_tokens=16, temperature=0.0, top_k=None, sample_rng=sample_rng)  # B,T
            gen_text = tokenizer.decode(idx[0].tolist())
            results.append(gen_text)
        return results
    finally:
        model.train(was_training)


def main():

    parser = argparse.ArgumentParser(description="Train a GPT model with Muon optimizer.")
    # Logging
    parser.add_argument('--run', type=str, default="default", help="Current run name (default: 'default').")
    parser.add_argument('--wandb', action='store_true', help="Enable logging to Weights & Biases, uses name from --run.")
    # FP8 training
    parser.add_argument('--compute-dtype', type=str, default='bf16', help="Data type for computation, supported: 'bf16', 'fp32').")
    parser.add_argument('--no-fa', action='store_true', help="Disable Flash Attention, for reproducibility.")
    parser.add_argument('--fp8', type=str, default='auto', choices=['auto', 'true', 'false'], help="Enable FP8 training, eval is always in compute dtype.")
    # Model architecture
    parser.add_argument('--depth', type=int, default=20, help='Number of transformer layers.')
    parser.add_argument('--aspect-ratio', type=int, default=64, help='Total embedding dimension will be depth * aspect_ratio.')
    parser.add_argument('--head-dim', type=int, default=128, help='Head dimension for multi-head attention. Total embedding dimension must be divisible by this.')
    parser.add_argument('--max-seq-len', type=int, default=2048, help='Context length (block size).')
    parser.add_argument('--window-pattern', type=str, default="SSSL", help='Sliding window pattern: L=full, S=half context')
    parser.add_argument('--moe', action='store_true', help='Use Mixture of Experts (MoE) layers instead of dense MLPs.')
    parser.add_argument("--num-experts", type=int, default=8, help="MoE: number of routed experts (plus one always-on shared, only when MoE enabled)")
    parser.add_argument("--top-k", type=int, default=2, help="MoE: active per-token routed experts (only when MoE enabled)")

    # Training horizon
    parser.add_argument('--dataset', type=str, default='climbmix', choices=['fineweb', 'climbmix'], help='Training dataset to use.')
    parser.add_argument('--num-iterations', type=int, default=-1, help='Maximum number of training steps. Set to -1 to calculate from params.')
    parser.add_argument('--target-flops', type=float, default=-1, help='Target FLOPs for training (-1 to disable).')
    parser.add_argument('--target-param-data-ratio', type=float, default=12, help='Calc num-iterations to maintain optimal data:param ratio (Chinchilla etc.). Measured empirically in Nanochat.')
    # Optimization
    parser.add_argument('--device-batch-size', type=int, default=32, help='Micro batch size per device.')
    parser.add_argument('--total-batch-size', type=int, default=-1, help='Total batch size across all devices. (default: -1, auto-calculate)')
    parser.add_argument('--embedding-lr', type=float, default=0.3, help='Base learning rate for embedding parameters.')
    parser.add_argument('--unembedding-lr', type=float, default=0.008, help='Base learning rate for unembedding parameters.')
    parser.add_argument('--weight-decay', type=float, default=0.28, help='Weight decay for Muon optimizer.')
    parser.add_argument('--matrix-lr', type=float, default=0.02, help='Base learning rate for matrix parameters.')
    parser.add_argument('--scalar-lr', type=float, default=0.5, help='Learning rate for scalars: resid_lambas, x0_lambdas.')
    parser.add_argument('--router-lr', type=float, default=0.005, help='Learning rate for MoE router gate parameters.')
    parser.add_argument('--warmup-steps', type=int, default=40, help='Number of steps for LR warmup')
    parser.add_argument('--warmdown-ratio', type=float, default=0.65, help='Ratio of iterations for LR warmdown')
    parser.add_argument('--final-lr-frac', type=float, default=0.05, help='Final LR fraction of initial LR')
    parser.add_argument('--resume', action='store_true', help='Whether to resume from the latest checkpoint if available.')
    parser.add_argument('--deterministic', action='store_true', help='Use deterministic settings for reproducibility.')
    # Evaluations
    parser.add_argument('--eval-every', type=int, default=250, help='Evaluate every N steps (-1 to disable, apart from 0 and last step).')
    parser.add_argument('--eval-tokens', type=int, default=80*524288, help='Number of tokens to use for evaluation.')
    parser.add_argument('--core-metric-every', type=int, default=2000, help='Evaluate core metric every N steps (-1 to disable).')
    parser.add_argument('--core-metric-max-per-task', type=int, default=500, help='Number of examples for core metric evaluation (-1 to use all).')
    parser.add_argument('--sample-every', type=int, default=2000, help='Generate samples every N steps (-1 to disable).')
    parser.add_argument('--save-every', type=int, default=-1, help='Save model every N steps (-1 to disable).')
    parser.add_argument('--log-every', type=int, default=1, help='Log training metrics every N steps.')
    parser.add_argument('--log-metrics', action='store_true', help='Collect and log detailed tensor metrics. Slows down training.')
    parser.add_argument('--log-wandb-every', type=int, default=10, help='Log selected training metrics to WandB every N steps.')
    # Optimizations
    # default: backward overlap disabled, all transformer layers form a single compiled region, all muon params of particular shape form single communication bucket
    # enable --backward-overlap and both layers-per-compiled-region and muon-params-per-bucket will set to sensible defaults (1 and world_size respectively)
    parser.add_argument('--backward-overlap', action='store_true', help='Overlap distributed optimizer comms with backward pass. When enabling, use --layers-per-compiled-region to control compiled regions split.')
    parser.add_argument('--cuda-graphs', action='store_true', help='Capture fixed-shape forward/backward microbatches; optimizers and schedules stay outside capture.')
    parser.add_argument('--layers-per-compiled-region', type=int, default=None, help='Number of layers per compiled region. Affects last grad_accum only. Valid values: -1 (all transformer layers) or positive int (default -1 if backward overlap disabled, 1 otherwise)')
    parser.add_argument('--muon-params-per-bucket', type=int, default=None, help='Number of Muon optimizer parameters per communication bucket. Valid values: -1 (one bucket per param shape) or positive value divisible by world_size. (defaults: -1 if backward overlap disabled, world_size otherwise).')
    args = parser.parse_args()

    # Run Guard
    run_path = os.path.join(BASE_DIR, "runs", args.run)
    print0 = print if os.environ.get("RANK", "0") == "0" else lambda *args, **kwargs: None
    if args.run != "default" and not args.resume and os.path.exists(run_path):
        print0(f"Run path '{run_path}' already exists. Exiting")
        exit(1)  # causes noisy torchrun error

    # DDP Init
    device, ddp_master, ddp_world_size = ddp_init()

    # Remove STOP file
    stop_filepath = os.path.join(run_path, "STOP")  # if created, training will exit gracefully at the current step
    stop_next_filepath = os.path.join(run_path, "STOP_NEXT")  # if created, training will exit gracefully at the next planned checkpoint save (e.g. 250 iter)
    if ddp_master and os.path.exists(stop_filepath):
        os.remove(stop_filepath)
    if ddp_master and os.path.exists(stop_next_filepath):
        os.remove(stop_next_filepath)

    # Resolve user config
    if args.layers_per_compiled_region is None:
        args.layers_per_compiled_region = 1 if args.backward_overlap else -1  # 1 is optimal on my 4x3090 d20; if overlap disabled then -1 to fuse all layers
    if args.muon_params_per_bucket is None:
        args.muon_params_per_bucket = ddp_world_size if args.backward_overlap else -1  # world_size if overlap enabled, otherwise group all params per shape
    user_config = vars(args).copy()

    # Compute setup and helpers
    enable_fp8 = (args.fp8 == "true" or (args.fp8 == "auto" and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9))
    if args.cuda_graphs:
        if not device.startswith('cuda') or args.deterministic or args.moe or args.log_metrics or enable_fp8 or args.backward_overlap:
            parser.error('--cuda-graphs currently requires CUDA, dense BF16/FP32 training, compilation, and no metrics or backward overlap')
        # Keep manual capture independent of any compiler-owned graph replay.
        torch._inductor.config.triton.cudagraphs = False
    synchronize = lambda: torch.cuda.synchronize() if device.startswith("cuda") else None
    compute_dtype = {'fp32': torch.float32, 'bf16': torch.bfloat16}[args.compute_dtype]
    wandb_logger = wandb_init("nanochat", args.run if args.wandb else None, user_config, ddp_master)
    resume_from_step = get_latest_checkpoint_step(run_path) if args.resume else None
    file_logger = FileLogger(run_path, resume_from_step=resume_from_step)
    file_logger.log('user_config', step=None, data=user_config)
    file_logger.log('provenance', step=None, data=collect_provenance(run_path))

    # Warnings
    warnings = []
    if args.no_fa:
        warnings.append("FA disabled, which may reduce training speed. Only set this flag if you need reproducibility.")
    if not enable_fp8:
        warnings.append("FP8 training disabled, which may reduce training speed. To enable, set --fp8=true or --fp8=auto on supported hardware.")
    if enable_fp8 and args.compute_dtype == 'fp32':
        warnings.append("Using FP8 training with FP32 compute. This is a valid but may lead to worse performance.")
    if args.backward_overlap and ddp_world_size == 1:
        warnings.append("Backward overlap requires multi-GPU run to have an effect.")
    if args.log_metrics:
        warnings.append("Detailed tensor metrics logging is enabled, which may slow down training.")
    if args.deterministic:
        warnings.append("Deterministic mode enabled. This will disable torch.compile and some optimizations and *will* reduce training speed.")
    if warnings:
        print0("!" * 120)
        print0("\n".join(warnings))
        print0("!" * 120)

    # Tokenizer
    tok_base_path = os.path.join(BASE_DIR, "tokenizer")
    tokenizer_path = os.path.join(tok_base_path, "tokenizer.pkl")
    tokenizer = pickle.load(open(tokenizer_path, "rb"))
    token_bytes_path = os.path.join(tok_base_path, "token_bytes.pt")
    with open(token_bytes_path, "rb") as f:
        token_bytes = torch.load(f, map_location=device)
    print0("Vocabulary size:", tokenizer.n_vocab)
   
    # Reproducibility
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.cuda.manual_seed_all(42)
    
    # Precision
    if device.startswith("cuda"):
        torch.set_float32_matmul_precision("high")  # uses tf32 instead of fp32 for matmuls

    # Determinism
    # Also need to disable torch.compile for reproducibility
    if args.deterministic:
        assert args.no_fa, "FA3 can't reliably be set to deterministic mode due to bug in upstream implementation, FA2 not tested"
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)

    # Model Setup
    def create_model_config(depth):
        # Hyperparameters
        vocab_size = tokenizer.n_vocab
        base_dim = depth * args.aspect_ratio
        model_dim = ((base_dim + args.head_dim-1) // args.head_dim) * args.head_dim  # nudge up towards closest multiple of head_dim
        num_heads = model_dim // args.head_dim
        # Model
        model_config = GPTConfig(
            sequence_len=args.max_seq_len,
            vocab_size=vocab_size,
            n_layer=depth,
            n_head=num_heads,
            n_embd=model_dim,
            window_pattern=args.window_pattern,
            moe_enable=args.moe,
            moe_experts=args.num_experts,
            moe_top_k=args.top_k,
        )
        return model_config

    model_config = create_model_config(args.depth)
    model = create_model(
        model_config=model_config,
        compute_dtype=compute_dtype,
        enable_fa=not args.no_fa,
        fp8_training=enable_fp8,
        enable_metrics=args.log_metrics,
        device=device
    )
    print0("Model configuration:")
    for k, v in model.config.to_dict().items():
        print0(f"  {k:>16}: {v}")
    file_logger.log('model_config', step=None, data=model.config.to_dict())

    # Sync across ranks - technically not needed since we seed identically
    if torch.distributed.is_initialized():
        with torch.no_grad():
            for p in model.parameters():
                torch.distributed.broadcast(p, src=0)
            for b in model.buffers():
                torch.distributed.broadcast(b, src=0)

    # FP8 Print
    num_linear = sum(1 for m in model.modules() if isinstance(m, torch.nn.Linear))
    num_eligible = sum([m.is_fp8_legal() for m in model.modules() if isinstance(m, LinearFP8)])
    print0(f"Layers eligible for FP8: {num_eligible} / {num_linear}")

    # Compile
    if not args.deterministic:
        # This by itself does not switch on compiled path yet, just makes it available.
        # To use, pass use_compiled_if_available=True to forward()
        model.compile_layer_regions(layers_per_region=args.layers_per_compiled_region)

    # Hyperparameter Scaling and Training Horizon
    # (1) Scaling laws / transfer recipe
    # - target_param_data_ratio: at fixed FLOPs, sweep model size vs training horizon,
    #   find the compute-optimal tokens/param ratio
    # - choose d12 as the main reference tuning point
    # - at/around d12, sweep batch size
    # - at/around d12, sweep learning-rate-related hyperparameters
    # - sweep weight decay across several depths, fit a transfer rule
    # - then use paper-based / empirical scaling rules to map reference hyperparameters
    #   from d12 to the actual target model
    param_counts: dict = model.number_scaling_params()
    print0("Model parameter counts:")
    for k, v in param_counts.items():
        print0(f"  {k:>20}: {v:>12,}")
    file_logger.log('params_counts', step=None, data=param_counts)
    scaling_params = param_counts['transformer_active'] + param_counts['lm_head']
    target_tokens = int(args.target_param_data_ratio * scaling_params)
    print0(f"Scaling info:")
    print0(f"  Scaling params (matrices + lm_head): {scaling_params:,}")
    print0(f"  Target tokens (scaling_params * target_param_data_ratio): {target_tokens:,}")

    model_d12_ref_config = create_model_config(depth=12)
    model_d12_ref = create_model(
        model_config=model_d12_ref_config,
        compute_dtype=compute_dtype,        # not relevant here
        enable_fa=not args.no_fa,           # not relevant here
        fp8_training=enable_fp8,            # not relevant here
        enable_metrics=args.log_metrics,    # not relevant here
        device="meta",
    )
    d12_params_dict = model_d12_ref.number_scaling_params()
    ref_d12_scaling_params = d12_params_dict['transformer_active'] + d12_params_dict['lm_head']
    print0(f"  Reference d12 scaling params (matrices + lm_head): {ref_d12_scaling_params:,}")
    ref_d12_target_tokens_D_REF = args.target_param_data_ratio * ref_d12_scaling_params
    ref_d12_batch_size_B_REF = 2**19    # 2**19=524288, measured empirically in nanochat for d12

    # (2) Batch size calculation
    if args.total_batch_size > 0:
        total_batch_size = args.total_batch_size
        print0(f"Using user-provided total_batch_size={total_batch_size} without scaling.")
    else:
        # Power Lines paper (Bopt=D^0.383), https://arxiv.org/abs/2505.13738
        target_token_ratio = target_tokens / ref_d12_target_tokens_D_REF
        proposed_batch_size = ref_d12_batch_size_B_REF * target_token_ratio**0.383
        total_batch_size = 2 ** round(math.log2(proposed_batch_size))
        print0(f"Calculated total_batch_size={total_batch_size} based on Power Lines scaling with "
               f"target_token_ratio={target_token_ratio:.2f}. Proposed batch size before rounding: {proposed_batch_size:.2f}")

    # (3) Learning rate scaling
    # SGD - linear is standard
    # AdamW - sqrt scaling is standard (lr_scale = batch_ratio ** 0.5)
    # Muon - blindly use AdamW scaling in our case
    batch_ratio = total_batch_size / ref_d12_batch_size_B_REF
    batch_lr_scale = batch_ratio ** 0.5

    # (4) Weight decay scaling
    # T_epoch framework, https://arxiv.org/abs/2405.13698
    scaled_weight_decay = args.weight_decay * math.sqrt(total_batch_size / ref_d12_batch_size_B_REF) * (ref_d12_target_tokens_D_REF / target_tokens)
    print0(f"Scaled weight decay: {args.weight_decay} -> {scaled_weight_decay}")

    # Grad Accumulation
    assert total_batch_size % (args.max_seq_len*args.device_batch_size*ddp_world_size) == 0
    grad_accum = total_batch_size // (args.max_seq_len*args.device_batch_size*ddp_world_size)
    print0(f"Training hyperparameters: micro_batch={args.device_batch_size}, total_batch_size={total_batch_size}, grad_accum={grad_accum}")

    # Optimizers
    # AdamW for embeddings and scalars, Muon for large matrix params
    adamw_optim, muon_optim, backward_scheduler = model.setup_optimizer(
        embedding_lr=args.embedding_lr * batch_lr_scale,
        matrix_lr=args.matrix_lr * batch_lr_scale,
        unembedding_lr=args.unembedding_lr * batch_lr_scale,
        scalar_lr=args.scalar_lr * batch_lr_scale,
        router_lr=args.router_lr * batch_lr_scale,
        smear_backout_lr=0.2,
        weight_decay=scaled_weight_decay,
        backward_overlap=args.backward_overlap,
        muon_params_per_bucket=args.muon_params_per_bucket,
        enable_metrics=args.log_metrics,
    )

    # Calc Max Steps
    flops_per_token = model.estimate_flops_per_token()
    flops_per_iter = flops_per_token * total_batch_size
    print0(f"Estimated FLOPs per token: {flops_per_token:e}")
    if args.num_iterations > 0:
        max_steps = args.num_iterations
        print0(f"Using user-provided num_iterations={max_steps} without scaling.")
    elif args.target_flops > 0:
        max_steps = round(args.target_flops / flops_per_iter)
        print0(f"Calculated max_steps={max_steps} based on target_flops={args.target_flops} and flops_per_batch={flops_per_iter}")
    else:
        max_steps = target_tokens // total_batch_size  # floor the division
        print0(f"Calculated max_steps={max_steps} based on scaling_params * target_param_data_ratio / total_batch_size")
    
    # Log calculated hyperparameters
    training_hyperparameters = {
        'max_seq_len': args.max_seq_len,
        'scaling_params': scaling_params,
        'target_tokens': target_tokens,
        'device_batch_size': args.device_batch_size,
        'total_batch_size': total_batch_size,
        'batch_ratio': batch_ratio,
        'batch_lr_scale': batch_lr_scale,
        'scaled_weight_decay': scaled_weight_decay,
        'grad_accum': grad_accum,
        'flops_per_token': flops_per_token,
        'flops_per_iter': flops_per_iter,
        'max_steps': max_steps,
    }
    file_logger.log('training_hyperparameters', step=None, data=training_hyperparameters)

    # WD for Optimizers
    def get_wd(step: int):
        # cosine decay to zero over the course of training
        return scaled_weight_decay * 0.5 * (1.0 + math.cos(math.pi * step / max_steps))

    # LR Scheduler
    def get_lr(step: int):
        warmup_steps = args.warmup_steps
        warmdown_steps = round(args.warmdown_ratio * max_steps)
        if step < warmup_steps:
            return (step+1) / warmup_steps
        if step <= max_steps - warmdown_steps:
            return 1.0
        else:
            progress = (max_steps - step) / warmdown_steps
            return (progress * 1.0) + (1.0 - progress) * args.final_lr_frac

    # Muon Momentum Scheduler
    def get_muon_momentum(step: int):
        warmdown_steps = round(args.warmdown_ratio * max_steps)
        warmdown_start = max_steps - warmdown_steps
        if step < 400:
            # linearly increase momentum from 0.85 to 0.97 over first 400 steps
            muon_frac = step / 400
            muon_momentum = (1.0 - muon_frac) * 0.85 + muon_frac * 0.97
            return muon_momentum
        elif step < max_steps - warmdown_steps:
            # keep momentum at 0.97 during main phase of training
            return 0.97
        else:
            # linearly decrease momentum from 0.97 to 0.90 over warmdown
            progress = (step - warmdown_start) / warmdown_steps
            muon_momentum = (1.0 - progress) * 0.97 + progress * 0.90
            return muon_momentum

    # Train Dataloader
    train_loader = DataLoader(
        dataset_or_folderpath=args.dataset,
        split="train",
        batch_size=args.device_batch_size,
        block_size=args.max_seq_len,
        tokenizer=tokenizer,
        device=device,
    )
    print0(f"Train dataloader initialized with dataset {args.dataset} shards {train_loader.first_shard} - {train_loader.last_shard}")

    # Eval Dataloader
    assert args.eval_tokens % (args.device_batch_size * args.max_seq_len * ddp_world_size) == 0
    eval_steps = args.eval_tokens // (args.device_batch_size * args.max_seq_len * ddp_world_size)
    print0(f"Eval BPB every {args.eval_every} steps, eval_steps={eval_steps}")
    eval_loader = DataLoader(
        dataset_or_folderpath=args.dataset,
        split="val",
        batch_size=args.device_batch_size,
        block_size=args.max_seq_len,
        tokenizer=tokenizer,
        device=device,
    )
    print0(f"Eval dataloader initialized with dataset {args.dataset} shards {eval_loader.first_shard} - {eval_loader.last_shard}")
    
    # Checkpoint Resume
    if args.resume:
        print0("Resuming from latest checkpoint...")
        loaded_vars = load_checkpoint(run_path, model, [adamw_optim, muon_optim], train_loader, device, step=resume_from_step)
        step = loaded_vars["step"]
        total_time = loaded_vars["total_time"]
        smooth_tloss = loaded_vars["smooth_tloss"]
        bpb, min_val_bpb = loaded_vars["val_bpb"], loaded_vars["min_val_bpb"]
        print0(f"Resumed checkpoint from step {step}")
        x, y = train_loader.get_last_batch_without_advancing()
    else:
        step, total_time, smooth_tloss, bpb, min_val_bpb = 0, 0.0, 0.0, float('inf'), float('inf')
        x, y = train_loader.get_batch_bos()

    # Capture only after restoring checkpoint state. Capture warms forward/backward
    # without optimizer updates or advancing the dataloader, then clears gradients.
    training_graph = None
    batch_transfer_done = None
    if args.cuda_graphs:
        model.train()
        capture_start = time.perf_counter()
        training_graph = TrainingGraph(model, x, y, grad_accum)
        synchronize()
        print0(f"Training graph ready in {time.perf_counter() - capture_start:.2f}s")
        batch_transfer_done = torch.cuda.Event()
        batch_transfer_done.record()

    # Training Loop
    do_gc = True
    start_step = step
    bpb_eval_data, core_metric_data, train_log_dict = None, None, None
    stop_tensor = torch.tensor(0, device=device)
    nsight_capture_step = 4  # hard coded, requires NANOREPRO_TRACE=1
    while True:
        total_flops = step * total_batch_size * flops_per_token

        # Stop File Check
        if ddp_master:
            if os.path.exists(stop_filepath):
                stop_tensor.fill_(1)
            if args.save_every > 0 and step > start_step and step % args.save_every == 0 and os.path.exists(stop_next_filepath):
                stop_tensor.fill_(1)
        if torch.distributed.is_initialized():
            torch.distributed.broadcast(stop_tensor, src=0)
        stop_requested = bool(stop_tensor.item())

        # BPB Evaluation
        # Always eval on step 0 to get a initial baseline
        if args.eval_every > 0 and (step % args.eval_every == 0 or step == max_steps):
            bpb, total_nats, total_bytes = evaluate_bpb(model, token_bytes, eval_loader, eval_steps, device)
            print0(f"BPB Eval {step} | BPB {bpb:.14f} | nats {total_nats:.1f} | bytes {total_bytes}")
            min_val_bpb = min(min_val_bpb, bpb)
            wandb_logger.log({'step': step, 'total_training_flops': total_flops, 'total_training_time': total_time, 'val/bpb': bpb, 'val/min_val_bpb': min_val_bpb})
            bpb_eval_data = {'val/bpb': bpb, 'val/total_nats': total_nats, 'val/total_bytes': total_bytes, 'val/min_val_bpb': min_val_bpb}
            file_logger.log0('bpb_eval', step, data=bpb_eval_data)

        # Core Metric
        if args.core_metric_every > 0 and step > start_step and (step % args.core_metric_every == 0 or step == max_steps):
            core_metric, core_results_list, core_eval_time = evaluate_core_metric(model, tokenizer, device, args.core_metric_max_per_task)
            print0(f"CORE {step} | core metric {core_metric:.14f} | dt {core_eval_time:.2f}s")
            core_accuracies = {result['task_label']: result['centered_accuracy'] for result in core_results_list}
            wandb_logger.log({'step': step, 'total_training_flops': total_flops, 'core_metric': core_metric, 'centered_results': core_accuracies})
            core_metric_data = {'core_metric': core_metric, 'centered_results': core_accuracies, 'core_eval_time': core_eval_time}
            file_logger.log0('core_metric', step, data=core_metric_data)

        # Generate
        if ddp_master and args.sample_every > 0 and step > start_step and (step % args.sample_every == 0 or step == max_steps):
            print0("Generating test samples...")
            generated_samples = generate_test_samples(model, tokenizer, device)
            print0("\n".join(generated_samples))
            file_logger.log0('generate', step, {'generated_samples': generated_samples})

        # Save Model
        if args.save_every > 0 and step > start_step and (step % args.save_every == 0 or step == max_steps or stop_requested):
            print0("Saving model...")
            loop_vars = {'step': step, 'total_time': total_time, 'smooth_tloss': smooth_tloss, 'val_bpb': bpb, 'min_val_bpb': min_val_bpb}
            checkpoint_md5sum, optim_md5sum = save_checkpoint(run_path, model, [adamw_optim, muon_optim], train_loader, loop_vars, user_config, training_hyperparameters)
            file_logger.log('save_model', step, {'checkpoint_md5sum': checkpoint_md5sum, 'optim_md5sum': optim_md5sum})

        # Exit Condition
        if step == max_steps or stop_requested:
            break

        # Training
        model.train()
        synchronize()
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        if is_trace_enabled() and step == nsight_capture_step:
            torch.cuda.profiler.start()
        ts = time.time()
        loss_accum = 0.0
        for opt in [adamw_optim, muon_optim]:
            opt.zero_grad(set_to_none=training_graph is None)
        fwd_metrics = []  # nested list: n_grad_accum, dict(...)
        for ga_idx in range(grad_accum):
            if training_graph is not None:
                record_event(f"graph_ga{ga_idx}.begin")
                loss_accum += training_graph.replay(x, y)
                record_event(f"graph_ga{ga_idx}.end")
            else:
                record_event(f"forward_ga{ga_idx}.begin")
                split_compiled_regions = args.backward_overlap and ddp_world_size > 1 and ga_idx == grad_accum - 1
                _, loss, metrics = model(x, y, return_logits=False, use_compiled_if_available=True, split_compiled_regions=split_compiled_regions)
                record_event(f"forward_ga{ga_idx}.end")
                fwd_metrics.append(metrics)  # may be None if metrics not enabled
                loss = loss / grad_accum
                loss_accum += loss.detach()
                if ga_idx == grad_accum - 1:
                    backward_scheduler.backward_overlap_begin()  # no-op if backward overlap is disabled
                record_event(f"backward_ga{ga_idx}.begin")
                loss.backward()
                record_event(f"backward_ga{ga_idx}.end")
            if batch_transfer_done is not None:
                # The loader reuses pinned host storage. Fast replay can enqueue
                # another fetch before the previous async H2D copy consumed it.
                batch_transfer_done.synchronize()
            x, y = train_loader.get_batch_bos()
            if batch_transfer_done is not None:
                batch_transfer_done.record()
        backward_scheduler.backward_overlap_end()  # no-op if backward overlap is disabled

        # LR Scheduler
        lrm = get_lr(step)
        for opt in [adamw_optim, muon_optim]:
            for group in opt.param_groups:
                group['lr'] = group['initial_lr'] * lrm
        muon_momentum = get_muon_momentum(step)
        muon_weight_decay = get_wd(step)
        for group in muon_optim.param_groups:
            group['momentum'] = muon_momentum
            group['weight_decay'] = muon_weight_decay

        # Update MoE balancing
        model.update_moe_balancing()
        model.zero_moe_counters()

        # Optimizer Step
        record_event("optim.begin")
        backward_scheduler.step_optimizers()
        record_event("optim.end")

        # Loss sync
        rank_tloss = loss_accum.clone()
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(loss_accum, op=torch.distributed.ReduceOp.AVG)

        # Sync & Time
        synchronize()
        if is_trace_enabled() and step == nsight_capture_step:
            torch.cuda.profiler.stop()
        max_mem = torch.cuda.max_memory_allocated() / (1024 ** 3) if device.startswith("cuda") else 0.0
        # Graph-private pools retain temporary buffers even when no live Python
        # tensor accounts for them in memory_allocated(). Report both measures.
        max_reserved_mem = torch.cuda.max_memory_reserved() / (1024 ** 3) if device.startswith("cuda") else 0.0
        dt = (time.time() - ts)
        total_time += dt

        # Logs
        tps = int(total_batch_size / dt)
        pct = step / max_steps * 100
        smooth_tloss = 0.9 * smooth_tloss + (1 - 0.9) * loss_accum.item()
        debiased_smooth_tloss = smooth_tloss / (1 - 0.9**(step+1))
        total_time_str = time.strftime("%H:%M:%S", time.gmtime(total_time))
        remaining_steps = max_steps - step
        eta_seconds = int(round(dt * remaining_steps))
        eta_hours, eta_sec_rem = divmod(eta_seconds, 3600)
        eta_str = f"{int(eta_hours):02d}:" + time.strftime("%M:%S", time.gmtime(eta_sec_rem))
        print0(f"Step {step}/{max_steps} ({pct:.2f}%) | "
                f"loss {debiased_smooth_tloss:.16f} {loss_accum.item():.4f} | "
                f"lrm {lrm:.3f} | dt {dt*1e3:.2f}ms | tps {tps:,} | "
                f"mem {max_mem:.3f} GB | reserved {max_reserved_mem:.3f} GB | shard {train_loader.shard_idx} | "
                f"time {total_time_str} | eta {eta_str}")
        if step % args.log_wandb_every == 0:
            wandb_logger.log({
                'step': step,
                'total_training_flops': total_flops,
                'total_training_time': total_time,
                'train/loss': debiased_smooth_tloss,
                'train/lrm': lrm,
                'train/dt': dt,
                'train/tok_per_sec': tps,
            })
        if step % args.log_every == 0 or step == max_steps-1:
            train_log_dict = {
                'step': step,
                'train/train_loss': loss_accum.item(),             # avg over ranks and GA
                'train/smooth_train_loss': debiased_smooth_tloss,  # avg over ranks and GA, smoothed, debiased
                'train/rank_tloss': rank_tloss.item(),             # avg over GA, this rank
                'train/lrm': lrm,
                'train/muon_momentum': muon_momentum,
                'train/muon_weight_decay': muon_weight_decay,
                'other/dt': dt,
                'other/tps': tps,
                'other/max_mem': max_mem,
                'other/max_reserved_mem': max_reserved_mem,
                'other/shard_idx': train_loader.shard_idx,
                'other/total_flops': total_flops,
                'other/total_time': total_time,
            }
            # Metrics - super ugly
            if args.log_metrics:
                opt_metrics = {**adamw_optim.get_metrics(), **muon_optim.get_metrics()}
                metrics_list = model.collect_metrics(fwd_metrics, opt_metrics)  # requires grads to still be attached
                train_log_dict['metrics'] = metrics_list
            file_logger.log('train', step, train_log_dict)
        
        # Advance Step
        step += 1

        # Custom GC, see Nanochat
        if do_gc:
            do_gc = False  # do once
            gc.collect()  # clear setup related leftovers
            gc.freeze()  # exclude current objects from gc
            gc.disable()  # completely disable auto gc
        elif step % 5000 == 0:
            gc.collect()  # manually collect from time to time

    file_logger.log('run_summary', step=None, data={
        'user_config': user_config,
        'model_config': model.config.to_dict(),
        'param_counts': param_counts,
        'training_hyperparameters': training_hyperparameters,
        'final_bpb_eval': bpb_eval_data,
        'final_core_metric': core_metric_data,
        'final_train_log': train_log_dict,
    })

    wandb_logger.finish()
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
