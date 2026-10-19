"""Measure MPS web-server memory and verify load/unload across six HTTP requests.

Starts a separate server on a checked, configurable loopback port. Requires macOS,
vmmap, the d24 checkpoint and tokenizer. This loads a real model: run when other
inference workloads are idle. The vmmap sample during generation affects timing.
"""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Checkout to serve (default: this script's repository)")
    parser.add_argument("--python", default=sys.executable, help="Server Python executable (default: current interpreter)")
    parser.add_argument("--run", default="d24")
    parser.add_argument("--port", type=int, default=18082, help="Unused loopback port for the temporary server")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for results.json and server.log")
    args = parser.parse_args()
    repo = args.repo.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if sys.platform != "darwin":
        parser.error("This measurement requires macOS vmmap and MPS")
    if not (repo / "scripts/chat_web.py").is_file():
        parser.error("--repo must contain scripts/chat_web.py")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if output_dir.exists():
        parser.error("--output-dir already exists; choose a new directory")
    # Refuse to attach to an existing server or accidentally benchmark it.
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", args.port))
        except OSError as exc:
            parser.error(f"Test port is unavailable: {exc}")
    output_dir.mkdir(parents=True, exist_ok=False)
    log_path = output_dir / "server.log"
    result_path = output_dir / "results.json"
    base = f"http://127.0.0.1:{args.port}"
    results = {}

    def snapshot(name):
        output = subprocess.check_output(['vmmap', '-summary', str(server.pid)], text=True)
        lines = [line.strip() for line in output.splitlines() if 'Physical footprint' in line]
        results[name] = lines
        print(name, lines, flush=True)

    def wait_unloaded(count):
        for _ in range(100):
            if log_path.read_text().count('Model unloaded run=') >= count:
                time.sleep(3)  # Allow macOS accounting/deferred deallocation to settle.
                return
            if server.poll() is not None:
                raise RuntimeError(log_path.read_text())
            time.sleep(.1)
        raise AssertionError('Model did not unload after response/disconnect')

    def post(route, body):
        request = urllib.request.Request(base + route, data=json.dumps(body).encode(),
                                         headers={'Content-Type': 'application/json'})
        return urllib.request.urlopen(request, timeout=90)

    with log_path.open('x') as log:
        server = subprocess.Popen([args.python, '-u', '-m', 'scripts.chat_web',
                                   f'--run={args.run}', '--device=mps', '--unload-after-response',
                                   '--host=127.0.0.1', f'--port={args.port}'],
                                  cwd=repo, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(300):
                if server.poll() is not None:
                    raise RuntimeError(log_path.read_text())
                try:
                    with urllib.request.urlopen(base + '/health', timeout=1) as response:
                        assert response.status == 200
                    break
                except OSError:
                    time.sleep(.1)
            else:
                raise RuntimeError('Server did not start')
            for route in ('/', '/v1/models'):
                with urllib.request.urlopen(base + route) as response:
                    assert response.status == 200
            assert 'Loading model run=' not in log_path.read_text()
            snapshot('startup_idle')

            started = time.perf_counter()
            text = ''
            first = None
            final = None
            with post('/v1/responses', {'model': 'nanochat', 'input': 'Tell me about yourself',
                                       'stream': True, 'max_output_tokens': 512,
                                       'temperature': .6, 'top_k': 50, 'seed': 42}) as response:
                for line in response:
                    if not line.startswith(b'data: '):
                        continue
                    event = json.loads(line[6:])
                    if event['type'] == 'response.output_text.delta':
                        if first is None:
                            first = time.perf_counter()
                            snapshot('during_generation')
                        text += event['delta']
                    if event['type'] == 'response.completed':
                        final = event['response']
            assert final is not None and text
            results['first_request'] = {'first_text_s': first - started,
                                        'elapsed_s': time.perf_counter() - started,
                                        'usage': final['usage'], 'text': text}
            wait_unloaded(1)
            snapshot('after_first_response')

            for number, route in enumerate(('/v1/chat/completions', '/v1/responses'), 2):
                body = {'model': 'nanochat', 'temperature': 0, 'seed': 42}
                if route.endswith('completions'):
                    body.update(messages=[{'role': 'user', 'content': 'What is the capital of France?'}], max_tokens=32)
                else:
                    body.update(input='What is the capital of France?', max_output_tokens=32)
                with post(route, body) as response:
                    answer = json.load(response)
                assert 'Paris' in json.dumps(answer), answer
                wait_unloaded(number)
                print(route, 'batch reload/unload passed', flush=True)

            with post('/v1/chat/completions', {'model': 'nanochat',
                      'messages': [{'role': 'user', 'content': 'What is the capital of France?'}],
                      'stream': True, 'max_tokens': 32, 'temperature': 0}) as response:
                chunks = response.read().decode()
            assert '[DONE]' in chunks
            wait_unloaded(4)
            print('chat completion stream passed', flush=True)

            with post('/v1/responses', {'model': 'nanochat', 'input': 'Tell me about yourself',
                                       'stream': True, 'max_output_tokens': 512, 'seed': 42}) as response:
                for line in response:
                    if line.startswith(b'data: ') and json.loads(line[6:])['type'] == 'response.output_text.delta':
                        break
            wait_unloaded(5)
            snapshot('after_client_disconnect')

            with post('/v1/responses', {'model': 'nanochat', 'input': 'What is the capital of France?',
                                       'max_output_tokens': 32, 'temperature': 0}) as response:
                assert 'Paris' in json.dumps(json.load(response))
            wait_unloaded(6)
            snapshot('after_six_requests')
            results['load_count'] = log_path.read_text().count('Loading model run=')
            results['unload_count'] = log_path.read_text().count('Model unloaded run=')
            assert results['load_count'] == results['unload_count'] == 6
            results['checks'] = 'Both APIs, streaming/batch, repeated reload, disconnect, retry, and startup without model passed'
            with result_path.open('x') as result_file:
                result_file.write(json.dumps(results, indent=2) + '\n')
            print(json.dumps(results['first_request'] | {'text': '<omitted>'}), flush=True)
        finally:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    main()
