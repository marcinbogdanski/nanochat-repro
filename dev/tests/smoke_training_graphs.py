"""Real-data training/evaluation/checkpoint/resume smoke test (two GPUs by default).

    CUDA_VISIBLE_DEVICES=0,1 uv run python -m dev.tests.smoke_training_graphs

Uses existing tokenizer/data read-only; keeps isolated logs/checkpoints in a new
temporary directory, printed on startup. No user run is overwritten.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import torch


def compare_runs(left, right, world_size):
    def compare(actual, expected):
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=.003)
        elif isinstance(expected, dict):
            assert actual.keys() == expected.keys()
            for key in expected:
                compare(actual[key], expected[key])
        elif isinstance(expected, (list, tuple)):
            assert len(actual) == len(expected)
            for a, e in zip(actual, expected):
                compare(a, e)
        else:
            assert actual == expected, (actual, expected)

    names = ['model_000006.pt'] + [f'optim_000006_rank{rank}.pt' for rank in range(world_size)]
    for name in names:
        expected = torch.load(left / name, map_location='cpu', weights_only=False)
        actual = torch.load(right / name, map_location='cpu', weights_only=False)
        compare(actual, expected)
    def losses(path):
        rows = [json.loads(line) for line in (path / 'train_log_rank0.jsonl').read_text().splitlines()]
        return {r['step']: r['train/train_loss'] for r in rows if r['event'] == 'train'}
    torch.testing.assert_close(losses(right), losses(left), atol=1e-5, rtol=1e-5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', type=int, default=2)
    args = parser.parse_args()
    source = Path(os.environ.get('NANOREPRO_BASE_PATH', Path.home() / '.cache/nanorepro'))
    root = Path(tempfile.mkdtemp(prefix='nanorepro-training-graphs-smoke-'))
    for name in ('tokenizer', 'base_data_climbmix', 'eval_bundle'):
        (root / name).symlink_to((source / name).resolve())
    print(f'Smoke artifacts: {root}', flush=True)
    env = dict(os.environ, NANOREPRO_BASE_PATH=str(root), OMP_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    common = [sys.executable, '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={args.gpus}',
              '-m', 'scripts.base_train', '--', '--depth=4', '--max-seq-len=128', '--device-batch-size=2',
              f'--total-batch-size={512 * args.gpus}', '--fp8=false', '--num-iterations=6', '--warmup-steps=2',
              '--eval-every=3', f'--eval-tokens={256 * args.gpus}', '--core-metric-every=-1',
              '--sample-every=-1', '--save-every=3']
    for name, extra in [('baseline', []), ('graphs', ['--cuda-graphs']), ('resume', ['--cuda-graphs', '--resume'])]:
        if name == 'resume':
            dest = root / 'runs/resume'
            dest.mkdir()
            src = root / 'runs/graphs'
            for path in list(src.glob('*000003*')) + list(src.glob('train_log_rank*.jsonl')):
                shutil.copy2(path, dest / path.name)
        print(f'Running {name}', flush=True)
        with (root / f'{name}.log').open('w') as log:
            subprocess.run(common + [f'--run={name}'] + extra, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    compare_runs(root / 'runs/baseline', root / 'runs/graphs', args.gpus)
    compare_runs(root / 'runs/graphs', root / 'runs/resume', args.gpus)
    print('Training, evaluation, model/optimizer checkpoints and resumed updates match.', flush=True)


if __name__ == '__main__':
    main()
