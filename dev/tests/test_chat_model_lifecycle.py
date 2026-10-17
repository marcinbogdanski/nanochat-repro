"""Model lifetime regressions. Run: uv run python -m dev.tests.test_chat_model_lifecycle"""
import pickle
import json
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from starlette.requests import Request
from nanorepro.tokenizer import ConversationRenderer
from scripts import chat_web as web


class ModelLifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (Path(web.BASE_DIR) / "tokenizer/tokenizer.pkl").open("rb") as f:
            cls.tokenizer = pickle.load(f)

    def setUp(self):
        self.renderer = ConversationRenderer(self.tokenizer)
        self.state = SimpleNamespace(
            lock=threading.Lock(), device="cpu", unload_after_response=True,
            model=None, engine=None, tokenizer=self.tokenizer,
            convo_renderer=self.renderer, max_position_embeddings=20480,
            stop_tokens=[self.renderer.assistant_end_token, self.renderer.bos_token],
        )
        self.loads = 0
        self.closed = 0
        self.fail_generation = False
        self.tokens = self.tokenizer.encode("Paris.<|assistant_end|>", allowed_special="all")

        def stream(*args, **kwargs):
            try:
                for index, token in enumerate(self.tokens):
                    if self.fail_generation:
                        raise RuntimeError("injected generation failure")
                    yield [token], ["stop" if index == len(self.tokens) - 1 else None]
            finally:
                self.closed += 1

        def batch(*args, **kwargs):
            if self.fail_generation:
                raise RuntimeError("injected generation failure")
            return [self.tokens], ["stop"]

        def load(state):
            if state.engine is None:
                self.loads += 1
                state.model = object()
                state.engine = SimpleNamespace(generate_stream=stream, generate_batch=batch)

        self.loader = patch.object(web, "ensure_model_loaded", side_effect=load)
        self.loader.start()
        self.addCleanup(self.loader.stop)
        self.request = Request({"type": "http", "app": SimpleNamespace(state=self.state)})

    def assert_unloaded(self):
        self.assertIsNone(self.state.model)
        self.assertIsNone(self.state.engine)
        self.assertFalse(self.state.lock.locked())

    def chunks(self, responses=True):
        function = web.stream_responses_sse_chunks if responses else web.stream_completions_sse_chunks
        return function(self.state, [self.renderer.assistant_start_token], "test", 0,
                        "nanochat", 0, 50, 16, 42)

    def test_both_streams_load_lazily_and_unload_after_completion(self):
        for responses in (True, False):
            with self.subTest(responses=responses):
                chunks = self.chunks(responses)
                self.assert_unloaded()
                result = list(chunks)
                if responses:
                    self.assertTrue(any("Paris" in c for c in result))
                else:
                    text = "".join(json.loads(c.removeprefix("data: "))["choices"][0]["delta"].get("content", "")
                                   for c in result if c != "data: [DONE]\n\n")
                    self.assertEqual(text, "Paris.")
                self.assert_unloaded()
        self.assertEqual(self.loads, 2)
        self.assertEqual(self.closed, 2)

    def test_disconnect_before_generation_does_not_load(self):
        for responses in (True, False):
            chunks = self.chunks(responses)
            next(chunks)  # Initial SSE metadata, before acquiring the model.
            chunks.close()
            self.assert_unloaded()
        self.assertEqual(self.loads, 0)

    def test_disconnect_during_generation_closes_engine_and_unloads(self):
        for responses in (True, False):
            chunks = self.chunks(responses)
            while self.state.engine is None:
                next(chunks)
            self.assertTrue(self.state.lock.locked())
            chunks.close()
            self.assert_unloaded()
        self.assertEqual(self.closed, 2)

    def test_stream_error_unloads_and_next_request_works(self):
        self.fail_generation = True
        self.assertTrue(any("response.failed" in c for c in list(self.chunks())))
        self.assert_unloaded()
        with self.assertRaisesRegex(RuntimeError, "injected"):
            list(self.chunks(responses=False))
        self.assert_unloaded()
        self.fail_generation = False
        self.assertTrue(any("response.completed" in c for c in list(self.chunks())))
        self.assert_unloaded()

    def test_both_nonstream_endpoints_unload_and_can_reload(self):
        for _ in range(2):
            chat = web.chat_completions(web.ChatRequest(model="nanochat", messages=[
                web.ChatMessage(role="user", content="Hello")]), self.request)
            self.assertEqual(chat["choices"][0]["message"]["content"], "Paris.")
            self.assert_unloaded()
            response = web.responses(web.ResponsesRequest(model="nanochat", input="Hello"), self.request)
            self.assertEqual(response["status"], "completed")
            self.assert_unloaded()
        self.assertEqual(self.loads, 4)

    def test_batch_error_unloads(self):
        self.fail_generation = True
        with self.assertRaisesRegex(RuntimeError, "injected"):
            web.responses(web.ResponsesRequest(model="nanochat", input="Hello"), self.request)
        self.assert_unloaded()

    def test_invalid_requests_do_not_load(self):
        self.state.max_position_embeddings = 1
        for body, endpoint in [
            (web.ResponsesRequest(model="nanochat", input="Hello"), web.responses),
            (web.ChatRequest(model="nanochat", messages=[web.ChatMessage(role="user", content="Hello")]), web.chat_completions),
        ]:
            with self.assertRaises(HTTPException) as error:
                endpoint(body, self.request)
            self.assertEqual(error.exception.status_code, 400)
        self.assertEqual(self.loads, 0)

    def test_resident_mode_reuses_model(self):
        self.state.unload_after_response = False
        for _ in range(2):
            list(self.chunks())
        self.assertEqual(self.loads, 1)
        self.assertIsNotNone(self.state.model)
        self.assertFalse(self.state.lock.locked())
        web.unload_model(self.state)
        self.assert_unloaded()

    def test_failed_load_releases_lock_and_allows_retry(self):
        with patch.object(web, "ensure_model_loaded", side_effect=RuntimeError("load failure")):
            with self.assertRaisesRegex(RuntimeError, "load failure"):
                with web.model_session(self.state):
                    self.fail("must not enter")
        self.assert_unloaded()
        list(self.chunks())
        self.assert_unloaded()

    def test_concurrent_requests_wait_until_model_released(self):
        entered = threading.Event()
        waiting = threading.Event()
        errors = []

        def request():
            waiting.set()
            try:
                with web.model_session(self.state):
                    entered.set()
                    self.assertIsNotNone(self.state.engine)
            except BaseException as error:
                errors.append(error)

        with web.model_session(self.state):
            worker = threading.Thread(target=request)
            worker.start()
            self.assertTrue(waiting.wait(2))
            self.assertFalse(entered.wait(0.1))
            self.assertEqual(self.loads, 1)
        worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        self.assertTrue(entered.is_set())
        self.assertEqual(self.loads, 2)
        self.assert_unloaded()


if __name__ == "__main__":
    unittest.main()
