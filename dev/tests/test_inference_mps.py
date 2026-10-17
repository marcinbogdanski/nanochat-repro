"""MPS inference regressions. Run: uv run python -m unittest dev.tests.test_inference_mps"""
import unittest
import torch
from dev.tests.test_inference import make_model
from nanorepro.engine import Engine, KVCache
from nanorepro.flash_attention import sdpa_attn_func
from nanorepro.inference import prepare_inference


@unittest.skipUnless(torch.backends.mps.is_available(), "Apple MPS required")
class MPSInferenceTests(unittest.TestCase):
    @torch.inference_mode()
    def test_attention_matches_fp32_reference_for_prefill_and_decode(self):
        torch.manual_seed(17)
        for dtype in (torch.bfloat16, torch.float16):
            for tq, tk, window in ((8, 8, -1), (8, 8, 3), (1, 19, -1), (1, 19, 3), (3, 19, 3)):
                with self.subTest(dtype=dtype, tq=tq, tk=tk, window=window):
                    q = torch.randn(2, tq, 2, 128, device="mps", dtype=dtype)
                    k, v = [torch.randn(2, tk, 2, 128, device="mps", dtype=dtype) for _ in range(2)]
                    expected = sdpa_attn_func(q.float(), k.float(), v.float(), True, (window, 0)).to(dtype)
                    for _ in range(2):
                        got = sdpa_attn_func(q, k, v, True, (window, 0))
                        self.assertEqual(got.dtype, dtype)
                        torch.testing.assert_close(got, expected, atol=0, rtol=0)

    @torch.inference_mode()
    def test_cpu_position_matches_gpu_position_and_repeats(self):
        model = prepare_inference(make_model("mps", torch.bfloat16))
        model.window_sizes = [(3, 0), (-1, 0)]
        tokens = torch.randint(0, 64, (1, 36), device="mps")
        reference = None
        for gpu_position in (False, True, False):
            cache = KVCache(model.config, 1, 40, model.compute_dtype, "mps")
            self.assertEqual(cache.cache_seqlens.device.type, "cpu")
            if gpu_position:
                cache.cache_seqlens = cache.cache_seqlens.to("mps")
            logits = [model(tokens[:, :4], kv_cache=cache)[0][:, -1].cpu()]
            for i in range(4, tokens.size(1)):
                logits.append(model(tokens[:, i:i+1], kv_cache=cache)[0][:, -1].cpu())
            got = torch.stack(logits)
            self.assertTrue(torch.isfinite(got).all())
            if reference is None:
                reference = got
            else:
                torch.testing.assert_close(got, reference, atol=0, rtol=0)
            self.assertEqual(cache.cache_seqlens.item(), tokens.size(1))
        # Static decode continues to need device-resident tensor positions.
        static = KVCache(model.config, 1, 40, model.compute_dtype, "mps", static_decode=True)
        self.assertEqual(static.cache_seqlens.device.type, "mps")

    @torch.inference_mode()
    def test_cached_matches_full_forward(self):
        model = prepare_inference(make_model("mps", torch.bfloat16))
        model.window_sizes = [(3, 0), (-1, 0)]
        tokens = torch.randint(0, 64, (1, 16), device="mps")
        cache = KVCache(model.config, 1, 16, model.compute_dtype, "mps")
        model(tokens[:, :3], kv_cache=cache)
        for end in range(4, 17):
            got = model(tokens[:, end-1:end], kv_cache=cache)[0][:, -1]
            expected = model(tokens[:, :end])[0][:, -1]
            # Batched prefill and single-token matmuls round differently in BF16.
            torch.testing.assert_close(got, expected, atol=.04, rtol=.02)

    @torch.inference_mode()
    def test_batch_and_cuda_flags_fall_back_to_eager(self):
        model = prepare_inference(make_model("mps", torch.bfloat16))
        expected = Engine(model).generate_batch([1, 2, 3], 8, temperature=0)
        engine = Engine(model, cuda_graphs=True, compile_decode=True)
        self.assertEqual(engine.generate_batch([1, 2, 3], 8, temperature=0), expected)
        self.assertIsNone(engine._decoder)
        many, reasons = engine.generate_batch([1, 2, 3], 8, num_samples=2, temperature=0)
        self.assertEqual(many, expected[0] * 2)
        self.assertEqual(reasons, expected[1] * 2)


if __name__ == "__main__":
    unittest.main()
