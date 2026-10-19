"""Compare actual web-server inference setup using a short, fixed prompt.

Run with the target checkout's Python; --repo selects its source tree.
Model loading and HTTP overhead are excluded. One warmup and three timed runs.
"""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

def check_attention():
    import torch
    from nanorepro.flash_attention import sdpa_attn_func

    torch.manual_seed(17)
    for dtype in (torch.bfloat16, torch.float16):
        for tq, tk, window in ((8, 8, -1), (8, 8, 3), (1, 19, -1), (1, 19, 3), (3, 19, 3)):
            q = torch.randn(2, tq, 2, 128, device="mps", dtype=dtype)
            k, v = [torch.randn(2, tk, 2, 128, device="mps", dtype=dtype) for _ in range(2)]
            expected = sdpa_attn_func(q.float(), k.float(), v.float(), True, (window, 0)).to(dtype)
            actual = sdpa_attn_func(q, k, v, True, (window, 0))
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


async def main(args):
    sys.path.insert(0, str(args.repo))
    # chat_web parses arguments at import time; supply only its own flags.
    sys.argv = ["short-prompt-benchmark", f"--run={args.run}"]
    import torch
    import scripts.chat_web as web

    with torch.inference_mode():
        check_attention()
    print("FP32-reference attention checks passed", flush=True)
    async with web.lifespan(web.app):
        state = web.app.state
        assert state.model.get_device().type == "mps"
        tokenizer = state.tokenizer
        text = "Tell me about yourself"
        prompt = [tokenizer.encode_single_token("<|bos|>"), tokenizer.encode_single_token("<|user_start|>")]
        prompt += tokenizer.encode(text)
        prompt += [tokenizer.encode_single_token("<|user_end|>"), tokenizer.encode_single_token("<|assistant_start|>")]
        trials = []
        reference = None
        for trial in range(4):
            tokens = []
            torch.mps.synchronize()
            start = time.perf_counter()
            stream = state.engine.generate_stream(prompt, 512, temperature=0.6, top_k=50, seed=42)
            first = None
            try:
                for column, reasons in stream:
                    if first is None:
                        torch.mps.synchronize()
                        first = time.perf_counter()
                    if column[0] is not None:
                        tokens.append(column[0])
            finally:
                stream.close()
            torch.mps.synchronize()
            end = time.perf_counter()
            if reference is None:
                reference = tokens
            assert tokens == reference, "Repeated requests produced different tokens"
            metrics = {
                "trial": trial, "warmup": trial == 0, "generated_tokens": len(tokens),
                "finish_reason": reasons[0], "elapsed_s": end - start,
                "first_token_ms": 1000 * (first - start),
                "request_tokens_per_s": len(tokens) / (end - start),
                "decode_tokens_per_s": (len(tokens) - 1) / (end - first),
            }
            print(json.dumps(metrics), flush=True)
            if trial:
                trials.append(metrics)
        result = {
            "branch": subprocess.check_output(["git", "-C", str(args.repo), "branch", "--show-current"], text=True).strip(),
            "commit": subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True).strip(),
            "macOS": platform.mac_ver()[0], "torch": str(torch.__version__),
            "torch_threads": torch.get_num_threads(), "device": "mps", "dtype": "bf16",
            "prompt": text, "prompt_tokens": len(prompt), "max_new_tokens": 512,
            "temperature": 0.6, "top_k": 50, "seed": 42,
            "attention_reference_checks": "passed", "repeat_tokens_identical": True,
            "response": tokenizer.decode(reference),
            "token_sha256": hashlib.sha256(json.dumps(reference).encode()).hexdigest(),
            "trials": trials,
            "medians": {key: statistics.median(t[key] for t in trials) for key in
                        ("elapsed_s", "first_token_ms", "request_tokens_per_s", "decode_tokens_per_s")},
        }
        with args.output.open("x") as output:
            output.write(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result["medians"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Checkout to benchmark (default: current directory)")
    parser.add_argument("--run", default="d24")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file; existing results are never overwritten")
    args = parser.parse_args()
    args.repo = args.repo.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if not (args.repo / "scripts/chat_web.py").is_file():
        parser.error("--repo must contain scripts/chat_web.py")
    if args.output.exists():
        parser.error("--output already exists; choose a new results file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(main(args))
