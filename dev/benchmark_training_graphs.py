"""Run matched, real-data training benchmarks and summarize complete step times.

CUDA_VISIBLE_DEVICES=0,1,2,3 uv run python -m dev.benchmark_training_graphs --run-prefix=d20-graphs
Each mode gets a fresh model, optimizer and dataloader. No checkpoints are written.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys


def summarize(run_path, warmup, world_size):
    ranks = []
    for rank in range(world_size):
        rows = [json.loads(line) for line in (run_path / f'train_log_rank{rank}.jsonl').read_text().splitlines()]
        ranks.append({r['step']: r for r in rows if r['event'] == 'train' and r['step'] >= warmup})
    steps = sorted(ranks[0])
    if not steps or any(sorted(rank) != steps for rank in ranks):
        raise ValueError('Missing measured steps/ranks')
    # All ranks synchronize their GPU at each boundary; use the slowest rank.
    times = [max(rank[step]['other/dt'] for rank in ranks) for step in steps]
    return dict(measured_steps=steps, step_seconds=times,
                median_step_s=statistics.median(times), mean_step_s=statistics.mean(times),
                min_step_s=min(times), max_step_s=max(times),
                peak_allocated_GiB=max(r['other/max_mem'] for rank in ranks for r in rank.values()),
                peak_reserved_GiB=max((r['other/max_reserved_mem'] for rank in ranks for r in rank.values()
                                       if 'other/max_reserved_mem' in r), default=None),
                final_loss=ranks[0][steps[-1]]['train/train_loss'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-prefix', required=True, help='New unique prefix under NANOREPRO_BASE_PATH/runs')
    parser.add_argument('--modes', nargs='+', choices=['default', 'overlap', 'graphs'], default=['default', 'overlap', 'graphs'])
    parser.add_argument('--gpus', type=int, default=4)
    parser.add_argument('--depth', type=int, default=20)
    parser.add_argument('--sequence-length', type=int, default=2048)
    parser.add_argument('--device-batch-size', type=int, default=8)
    parser.add_argument('--grad-accum', type=int, default=16)
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--warmup', type=int, default=4, help='Exclude these initial steps from timing')
    args = parser.parse_args()
    if not 0 <= args.warmup < args.steps or min(args.gpus, args.depth, args.sequence_length, args.device_batch_size, args.grad_accum) < 1:
        parser.error('Need positive dimensions and 0 <= warmup < steps')
    base = Path(os.environ.get('NANOREPRO_BASE_PATH', Path.home() / '.cache/nanorepro'))
    tokens = args.gpus * args.sequence_length * args.device_batch_size * args.grad_accum
    env = dict(os.environ, OMP_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    for mode in args.modes:
        name = f'{args.run_prefix}-{mode}'
        run_path = base / 'runs' / name
        if run_path.exists():
            parser.error(f'Run already exists: {run_path}')
        cmd = [sys.executable, '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={args.gpus}',
               '-m', 'scripts.base_train', '--', f'--run={name}', f'--depth={args.depth}',
               f'--max-seq-len={args.sequence_length}', f'--device-batch-size={args.device_batch_size}',
               f'--total-batch-size={tokens}', f'--num-iterations={args.steps}', '--fp8=false',
               '--eval-every=-1', f'--eval-tokens={tokens // args.grad_accum}',
               '--core-metric-every=-1', '--sample-every=-1', '--save-every=-1']
        if mode == 'overlap':
            cmd.append('--backward-overlap')
        if mode == 'graphs':
            cmd.append('--cuda-graphs')
        print(json.dumps({'mode': mode, 'command': cmd}), flush=True)
        subprocess.run(cmd, env=env, check=True)
        result = dict(mode=mode, tokens_per_step=tokens, **summarize(run_path, args.warmup, args.gpus))
        result['tokens_per_second'] = tokens / result['median_step_s']
        (run_path / 'benchmark.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
