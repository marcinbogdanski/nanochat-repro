"""CUDA training-graph correctness, including accumulation and optimizer resume.

    uv run python -m unittest dev.tests.test_training_graph
"""
import copy
import unittest
from unittest.mock import patch
import torch
from nanorepro.checkpoint import create_model
from nanorepro.gpt import GPTConfig
from nanorepro.training_graph import TrainingGraph


def setup(dtype, fa):
    torch.manual_seed(42)
    model = create_model(GPTConfig(64, 256, 2, 1, 128, "SL"), dtype, fa, False, False, "cuda")
    model.compile_layer_regions(-1)
    opts = model.setup_optimizer(.003, .002, .003, .005, .003, .002, .01)[:2]
    return model, opts


def snapshot(model, opts):
    return copy.deepcopy((model.state_dict(), [opt.state_dict() for opt in opts]))


def restore(state, model, opts):
    model.load_state_dict(state[0])
    for opt, saved in zip(opts, state[1]):
        opt.load_state_dict(copy.deepcopy(saved))


def step(model, opts, batches, graph, step_idx):
    for opt in opts:
        opt.zero_grad(set_to_none=graph is None)
        for group in opt.param_groups:
            group['lr'] = .001 / (step_idx + 1)
    opts[1].param_groups[0]['momentum'] = .85 + .01 * step_idx
    losses = []
    for x, y in batches:
        if graph is None:
            _, loss, _ = model(x, y, return_logits=False, use_compiled_if_available=True)
            loss = loss / len(batches)
            loss.backward()
        else:
            loss = graph.replay(x, y)
        losses.append(loss.detach().clone())
    grads = {name: p.grad.clone() for name, p in model.named_parameters()}
    for opt in opts:
        opt.step()
    return torch.stack(losses), grads, snapshot(model, opts)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TrainingGraphTests(unittest.TestCase):
    def test_distributed_adamw_views_allow_backward_capture(self):
        from nanorepro.adamw import DistAdamW
        torch._dynamo.reset()
        model, opts = setup(torch.float32, False)
        # Construction needs rank metadata; no collectives run in this test.
        with patch('torch.distributed.get_rank', return_value=0), patch('torch.distributed.get_world_size', return_value=2):
            optimizer = DistAdamW(opts[0].param_groups)
        for buffers in optimizer.param_buffers:
            self.assertIsNone(buffers['param_slice'].grad_fn)
        x = torch.randint(256, (2, 64), device='cuda')
        graph = TrainingGraph(model, x, x, 1)
        self.assertTrue(torch.isfinite(graph.replay(x, x)))
        torch._dynamo.reset()

    def test_accumulation_updates_and_resume(self):
        torch.set_num_threads(2)
        cases = [(torch.float32, False)]
        if torch.cuda.get_device_capability()[0] >= 8:
            cases.append((torch.bfloat16, True))
        for dtype, fa in cases:
            with self.subTest(dtype=dtype):
                torch._dynamo.reset()
                model, opts = setup(dtype, fa)
                initial = snapshot(model, opts)
                batches = [[(torch.randint(256, (2, 64), device='cuda'),
                             torch.randint(256, (2, 64), device='cuda')) for _ in range(3)]
                           for _ in range(4)]
                expected = [step(model, opts, batch, None, i) for i, batch in enumerate(batches)]
                restore(initial, model, opts)
                graph = TrainingGraph(model, *batches[0][0], grad_accum=3)
                # Capturing must not update parameters or optimizer state.
                torch.testing.assert_close(snapshot(model, opts), initial, atol=0, rtol=0)
                for i, batch in enumerate(batches):
                    got = step(model, opts, batch, graph, i)
                    # BF16 FA backward has nondeterministic reductions; FP32 is tighter.
                    tol = 1e-5 if dtype == torch.float32 else .003
                    torch.testing.assert_close(got, expected[i], atol=tol, rtol=tol)
                    if i == 1:
                        saved = snapshot(model, opts)
                        del graph
                        model, opts = setup(dtype, fa)
                        restore(saved, model, opts)
                        graph = TrainingGraph(model, *batches[i+1][0], grad_accum=3)
                with self.assertRaisesRegex(ValueError, "shapes"):
                    graph.replay(batches[0][0][0][:, :8], batches[0][0][1][:, :8])
                opts[0].zero_grad(set_to_none=True)
                with self.assertRaisesRegex(RuntimeError, "replaced"):
                    graph.replay(*batches[0][0])
                del graph, model, opts
                torch._dynamo.reset()


if __name__ == '__main__':
    unittest.main()
