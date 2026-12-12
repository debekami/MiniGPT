import asyncio
import concurrent.futures
import json
import os
import sys
import threading
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi.testclient import TestClient
from pydantic import ValidationError

from minigpt.api import AppSettings, create_app
from minigpt.api.settings import DEFAULT_DATABASE_PATH
from minigpt.api.settings import DEFAULT_MAX_ALLOWED_NEW_TOKENS
from minigpt.api.request_limits import (
    MAX_CHAT_HISTORY_MESSAGES,
    MAX_MESSAGE_LENGTH,
    MAX_REQUEST_BODY_BYTES,
    RequestBodyLimitMiddleware,
)
from minigpt.api.schemas import (
    AssistantMessage,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ConversationChatRequest,
    GenerationOptions,
    HealthResponse,
    ModelInfo,
    ModelListItem,
    ModelListResponse,
)
from minigpt.conversation import format_history
from minigpt.runtime import GenerationConfig
from minigpt.runtime.inference import (
    HARD_MAX_NEW_TOKENS,
    MAX_QUEUED_GENERATIONS,
)
from minigpt.runtime import inference as inference_module
from minigpt.runtime import InferenceRuntime
from minigpt.storage import (
    ConcurrentConversationUpdateError,
    ConversationStore,
)


class FakeRuntime:
    info = {
        "checkpoint_path": "private/checkpoint/path",
        "device": "cpu",
        "parameter_count": 30,
        "context_length": 8,
        "vocab_size": 3,
        "tokenizer_type": "char",
    }


class CharacterCountTokenizer:
    vocab_size = 512

    def encode(self, text):
        return list(range(len(text)))


class RuntimeModel:
    context_length = 512

    def set_training(self, mode):
        self.training = mode

    def parameters(self):
        return []


class RuntimeTokenizer:
    vocab_size = 512

    def encode(self, text):
        return list(range(len(text)))

    def decode(self, tokens):
        return ""


class FakeChatRuntime(FakeRuntime):
    def __init__(self, *, context_length=512, failure=None):
        self.info = {**self.info, "context_length": context_length}
        self.tokenizer = CharacterCountTokenizer()
        self.generation = GenerationConfig(6, 0.0, 3)
        self.failure = failure
        self.calls = []

    def generate_text(self, prompt, generation=None):
        self.calls.append((prompt, generation))
        if self.failure is not None:
            raise self.failure
        return prompt + " test answer\n<|user|>: injected marker"


class BlockingChatRuntime(FakeChatRuntime):
    def __init__(self):
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()
        self.second_started = threading.Event()
        self.active = 0
        self.max_active = 0
        self._active_guard = threading.Lock()

    def generate_text(self, prompt, generation=None):
        with self._active_guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            index = len(self.calls) + 1
            self.calls.append((prompt, generation))
            if index == 2:
                self.second_started.set()
        try:
            if index == 1:
                self.started.set()
                if not self.release.wait(timeout=5):
                    raise TimeoutError("test generation was not released")
            return prompt + f" answer-{index}"
        finally:
            with self._active_guard:
                self.active -= 1


class RequestBodyLimitMiddlewareTests(unittest.TestCase):
    def run_middleware(self, chunks, *, headers=(), limit=4, downstream=None):
        middleware = RequestBodyLimitMiddleware(
            downstream or self.consume_request,
            max_body_bytes=limit,
        )
        messages = iter(chunks)
        sent = []

        async def receive():
            return next(messages)

        async def send(message):
            sent.append(message)

        asyncio.run(
            middleware(
                {"type": "http", "headers": list(headers)},
                receive,
                send,
            )
        )
        return sent

    async def consume_request(self, scope, receive, send):
        request = await receive()
        self.received_body = request["body"]
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    def test_rejects_oversized_chunked_body_without_content_length(self):
        self.received_body = None
        sent = self.run_middleware(
            [
                {"type": "http.request", "body": b"1234", "more_body": True},
                {"type": "http.request", "body": b"5", "more_body": False},
            ]
        )

        self.assertEqual(sent[0]["status"], 413)
        self.assertEqual(
            json.loads(sent[1]["body"]),
            {"detail": "Request body exceeds the maximum allowed size of 4 bytes."},
        )
        self.assertIsNone(self.received_body)

    def test_accepts_body_exactly_at_limit_without_content_length(self):
        self.received_body = None
        sent = self.run_middleware(
            [
                {"type": "http.request", "body": b"12", "more_body": True},
                {"type": "http.request", "body": b"34", "more_body": False},
            ]
        )

        self.assertEqual(sent[0]["status"], 200)
        self.assertEqual(self.received_body, b"1234")

    def test_rejects_declared_oversized_body_before_reading(self):
        middleware = RequestBodyLimitMiddleware(self.consume_request, max_body_bytes=4)
        sent = []

        async def receive():
            self.fail("middleware should reject from Content-Length first")

        async def send(message):
            sent.append(message)

        asyncio.run(
            middleware(
                {
                    "type": "http",
                    "headers": [(b"content-length", b"5")],
                },
                receive,
                send,
            )
        )
        self.assertEqual(sent[0]["status"], 413)


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.database_temp = tempfile.TemporaryDirectory()
        self.database_path = Path(self.database_temp.name) / "api.sqlite3"

    def tearDown(self):
        self.database_temp.cleanup()

    def make_settings(self, **kwargs):
        kwargs.setdefault("database_path", self.database_path)
        return AppSettings(**kwargs)

    def wait_for_queued_generations(self, runtime, expected):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            with runtime._generation_condition:
                queued = len(runtime._generation_waiters)
            if queued >= expected:
                return
            time.sleep(0.005)
        self.fail(f"expected {expected} queued API calls, got {queued}")

    def test_settings_defaults_environment_and_validation(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = AppSettings.from_env()

        self.assertEqual(settings.checkpoint, Path("checkpoints/MiniGPTv2_SFT"))
        self.assertEqual(settings.database_path, DEFAULT_DATABASE_PATH)
        self.assertEqual(settings.device, "cpu")
        self.assertEqual(settings.model_id, "minigpt")
        self.assertEqual(settings.generation, GenerationConfig())
        self.assertEqual(settings.max_allowed_new_tokens, HARD_MAX_NEW_TOKENS)
        self.assertEqual(DEFAULT_MAX_ALLOWED_NEW_TOKENS, HARD_MAX_NEW_TOKENS)

        environment = {
            "MINIGPT_CHECKPOINT": "./models/current",
            "MINIGPT_DATABASE_PATH": "./data/test.sqlite3",
            "MINIGPT_DEVICE": "GPU",
            "MINIGPT_MODEL_ID": "  local-gpt  ",
            "MINIGPT_MAX_NEW_TOKENS": "32",
            "MINIGPT_TEMPERATURE": "0.8",
            "MINIGPT_TOP_K": "12",
            "MINIGPT_MAX_ALLOWED_NEW_TOKENS": "64",
        }
        with mock.patch.dict(os.environ, environment, clear=True):
            configured = AppSettings.from_env()
        self.assertEqual(configured.checkpoint, Path("./models/current"))
        self.assertEqual(configured.database_path, Path("./data/test.sqlite3"))
        self.assertEqual(configured.device, "gpu")
        self.assertEqual(configured.model_id, "local-gpt")
        self.assertEqual(configured.generation, GenerationConfig(32, 0.8, 12))
        self.assertEqual(configured.max_allowed_new_tokens, 64)

        with mock.patch.dict(
            os.environ,
            {"MINIGPT_MAX_ALLOWED_NEW_TOKENS": str(HARD_MAX_NEW_TOKENS)},
            clear=True,
        ):
            at_hard_limit = AppSettings.from_env()
        self.assertEqual(at_hard_limit.max_allowed_new_tokens, HARD_MAX_NEW_TOKENS)

        with mock.patch.dict(
            os.environ,
            {"MINIGPT_MAX_ALLOWED_NEW_TOKENS": "64"},
            clear=True,
        ):
            lowered_limit = AppSettings.from_env()
        self.assertEqual(lowered_limit.max_allowed_new_tokens, 64)
        self.assertEqual(lowered_limit.max_new_tokens, 64)

        invalid_environments = (
            {"MINIGPT_DEVICE": "tpu"},
            {"MINIGPT_CHECKPOINT": "  "},
            {"MINIGPT_DATABASE_PATH": "  "},
            {"MINIGPT_MODEL_ID": "  "},
            {"MINIGPT_MAX_NEW_TOKENS": "many"},
            {"MINIGPT_TEMPERATURE": "nan"},
            {"MINIGPT_TOP_K": "0"},
            {"MINIGPT_MAX_ALLOWED_NEW_TOKENS": "-1"},
            {
                "MINIGPT_MAX_ALLOWED_NEW_TOKENS": str(
                    HARD_MAX_NEW_TOKENS + 1
                )
            },
            {
                "MINIGPT_MAX_NEW_TOKENS": "20",
                "MINIGPT_MAX_ALLOWED_NEW_TOKENS": "10",
            },
        )
        for values in invalid_environments:
            with self.subTest(values=values), mock.patch.dict(os.environ, values, clear=True):
                with self.assertRaises(ValueError):
                    AppSettings.from_env()

    def test_pydantic_models_validate_messages_requests_and_responses(self):
        user = ChatMessage(role="user", content="Hello")
        assistant = ChatMessage(role="assistant", content="Hi")
        self.assertEqual(user.content, "Hello")
        with self.assertRaises(ValidationError):
            ChatMessage(role="system", content="No system role")
        for content in ("", "   "):
            with self.subTest(content=content), self.assertRaises(ValidationError):
                ChatMessage(role="user", content=content)

        options = GenerationOptions(max_new_tokens=5, temperature=0.0, top_k=2)
        options.validate_server_limit(5)
        with self.assertRaises(ValueError):
            options.validate_server_limit(4)
        for invalid in (
            {"max_new_tokens": -1},
            {"max_new_tokens": True},
            {"temperature": -0.1},
            {"temperature": float("nan")},
            {"temperature": float("inf")},
            {"temperature": True},
            {"top_k": 0},
            {"top_k": False},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                GenerationOptions(**invalid)

        request = ChatRequest(
            messages=[user, assistant, user],
            generation=GenerationOptions(temperature=0.5),
        )
        self.assertEqual(len(request.messages), 3)
        with self.assertRaises(ValidationError):
            ChatRequest(messages=[])
        with self.assertRaises(ValidationError):
            ChatRequest(messages=[assistant])

        response = ChatResponse(
            model="minigpt",
            message=AssistantMessage(role="assistant", content="Hello"),
        )
        self.assertEqual(response.message.role, "assistant")
        with self.assertRaises(ValidationError):
            ChatResponse(
                model="minigpt",
                message=ChatMessage(role="user", content="Wrong role"),
            )

        info = ModelInfo(
            id="minigpt",
            context_length=8,
            vocab_size=3,
            parameter_count=30,
            tokenizer_type="char",
            device="cpu",
        )
        listing = ModelListResponse(data=[ModelListItem(id=info.id)])
        self.assertEqual(listing.data[0].id, "minigpt")
        self.assertEqual(HealthResponse(status="ok", model_loaded=True).status, "ok")

    def test_request_schema_limits_accept_boundaries_and_reject_excess(self):
        ChatMessage(role="user", content="x" * MAX_MESSAGE_LENGTH)
        ConversationChatRequest(message="x" * MAX_MESSAGE_LENGTH)
        with self.assertRaises(ValidationError):
            ChatMessage(role="user", content="x" * (MAX_MESSAGE_LENGTH + 1))
        with self.assertRaises(ValidationError):
            ConversationChatRequest(message="x" * (MAX_MESSAGE_LENGTH + 1))

        messages = [
            ChatMessage(
                role="user" if index % 2 == 0 else "assistant",
                content="x",
            )
            for index in range(MAX_CHAT_HISTORY_MESSAGES)
        ]
        request = ChatRequest(messages=messages)
        self.assertEqual(len(request.messages), MAX_CHAT_HISTORY_MESSAGES)
        with self.assertRaises(ValidationError):
            ChatRequest(messages=messages + [ChatMessage(role="assistant", content="x")])

    def test_lifespan_loads_one_runtime_exposes_state_and_cleans_up(self):
        settings = self.make_settings(
            checkpoint="models/test-checkpoint",
            device="cpu",
            model_id="test-model",
            max_new_tokens=4,
            temperature=0.2,
            top_k=2,
            max_allowed_new_tokens=4,
        )
        app = create_app(settings)

        with mock.patch(
            "minigpt.api.app.InferenceRuntime.from_checkpoint",
            return_value=FakeRuntime(),
        ) as load_runtime:
            with TestClient(app) as client:
                self.assertIs(app.state.settings, settings)
                self.assertIsInstance(app.state.runtime, FakeRuntime)
                self.assertIsInstance(app.state.conversation_store, ConversationStore)
                response = client.get("/api/health")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(
                    response.json(),
                    {"status": "ok", "model_loaded": True},
                )
                self.assertNotIn("checkpoint_path", response.json())

            self.assertIsNone(app.state.runtime)
            self.assertIsNone(app.state.conversation_store)

        load_runtime.assert_called_once_with(
            settings.checkpoint,
            device="cpu",
            generation=GenerationConfig(4, 0.2, 2),
            effort_samples={"low": 1, "medium": 4, "high": 16},
        )

    def test_lifespan_reads_environment_when_settings_are_omitted(self):
        environment = {
            "MINIGPT_CHECKPOINT": "env-checkpoint",
            "MINIGPT_DATABASE_PATH": str(self.database_path),
            "MINIGPT_DEVICE": "cpu",
            "MINIGPT_MODEL_ID": "env-model",
        }
        with mock.patch.dict(os.environ, environment, clear=True):
            app = create_app()
            with mock.patch(
                "minigpt.api.app.InferenceRuntime.from_checkpoint",
                return_value=FakeRuntime(),
            ) as load_runtime:
                with TestClient(app):
                    self.assertEqual(app.state.settings.model_id, "env-model")
                    self.assertEqual(app.state.settings.checkpoint, Path("env-checkpoint"))
                load_runtime.assert_called_once()

    def test_invalid_checkpoint_prevents_application_startup(self):
        app = create_app(self.make_settings(checkpoint="invalid-checkpoint"))
        with mock.patch(
            "minigpt.api.app.InferenceRuntime.from_checkpoint",
            side_effect=ValueError("invalid checkpoint contents"),
        ) as load_runtime:
            async def enter_lifespan():
                async with app.router.lifespan_context(app):
                    self.fail("application must not start without its model")

            with self.assertRaisesRegex(ValueError, "invalid checkpoint"):
                asyncio.run(enter_lifespan())
            self.assertIsNone(app.state.runtime)
        load_runtime.assert_called_once()

    def test_health_is_unavailable_without_started_runtime(self):
        app = create_app(self.make_settings())
        with mock.patch(
            "minigpt.api.app.InferenceRuntime.from_checkpoint",
            return_value=FakeRuntime(),
        ):
            with TestClient(app) as client:
                app.state.runtime = None
                response = client.get("/api/health")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json(),
            {"status": "unavailable", "model_loaded": False},
        )

    def test_model_endpoints_publish_configured_id_and_safe_runtime_metadata(self):
        settings = self.make_settings(model_id="configured-model")
        app = create_app(settings)
        with mock.patch(
            "minigpt.api.app.InferenceRuntime.from_checkpoint",
            return_value=FakeRuntime(),
        ):
            with TestClient(app) as client:
                listing = client.get("/api/models")
                self.assertEqual(listing.status_code, 200)
                self.assertEqual(
                    listing.json(),
                    {"data": [{"id": "configured-model", "object": "model"}]},
                )

                detail = client.get("/api/models/configured-model")
                self.assertEqual(detail.status_code, 200)
                self.assertEqual(
                    detail.json(),
                    {
                        "id": "configured-model",
                        "object": "model",
                        "context_length": 8,
                        "vocab_size": 3,
                        "parameter_count": 30,
                        "tokenizer_type": "char",
                        "device": "cpu",
                        "generation_defaults": {
                            "max_new_tokens": 96,
                            "temperature": 0.0,
                            "top_k": 10,
                            "top_p": None,
                            "effort": "low",
                            "effort_samples": {"low": 1, "medium": 4, "high": 16},
                            "max_allowed_new_tokens": 512,
                        },
                    },
                )
                response_text = listing.text + detail.text
                self.assertNotIn("checkpoint_path", response_text)
                self.assertNotIn("private/checkpoint/path", response_text)

                missing = client.get("/api/models/other-model")
                self.assertEqual(missing.status_code, 404)
                self.assertEqual(missing.json()["detail"], "Model not found")

    def test_model_endpoints_return_503_when_runtime_is_unavailable(self):
        app = create_app(self.make_settings(model_id="configured-model"))
        with mock.patch(
            "minigpt.api.app.InferenceRuntime.from_checkpoint",
            return_value=FakeRuntime(),
        ):
            with TestClient(app) as client:
                app.state.runtime = None
                listing = client.get("/api/models")
                detail = client.get("/api/models/configured-model")

        self.assertEqual(listing.status_code, 503)
        self.assertEqual(detail.status_code, 503)

    def make_chat_app(self, runtime, *, max_allowed_new_tokens=64):
        settings = self.make_settings(
            model_id="configured-model",
            max_new_tokens=6,
            temperature=0.0,
            top_k=3,
            max_allowed_new_tokens=max_allowed_new_tokens,
        )
        app = create_app(settings)
        return app, settings

    def test_chat_formats_history_calls_runtime_and_returns_assistant_text(self):
        runtime = FakeChatRuntime()
        app, settings = self.make_chat_app(runtime)
        request = {
            "messages": [
                {"role": "user", "content": "Cześć"},
                {"role": "assistant", "content": "Hej!"},
                {"role": "user", "content": "Opowiedz coś krótkiego"},
            ],
            "generation": {
                "max_new_tokens": 9,
                "temperature": 0.7,
                "top_k": 10,
            },
        }

        with (
            mock.patch(
                "minigpt.api.app.InferenceRuntime.from_checkpoint",
                return_value=runtime,
            ),
            mock.patch("minigpt.api.app.logger.exception"),
        ):
            with TestClient(app) as client:
                response = client.post("/api/chat", json=request)

        expected_prompt = format_history(
            [["Cześć", "Hej!"], ["Opowiedz coś krótkiego", None]]
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "model": "configured-model",
                "message": {"role": "assistant", "content": "test answer"},
            },
        )
        self.assertEqual(
            runtime.calls,
            [
                (
                    expected_prompt,
                    GenerationConfig(max_new_tokens=9, temperature=0.7, top_k=10),
                )
            ],
        )
        self.assertEqual(runtime.generation, GenerationConfig(6, 0.0, 3))
        self.assertEqual(settings.generation, GenerationConfig(6, 0.0, 3))

    def test_chat_uses_runtime_defaults_when_generation_is_omitted(self):
        runtime = FakeChatRuntime()
        app, _ = self.make_chat_app(runtime)
        with mock.patch(
            "minigpt.api.app.InferenceRuntime.from_checkpoint",
            return_value=runtime,
        ):
            with TestClient(app) as client:
                response = client.post(
                    "/api/chat",
                    json={"messages": [{"role": "user", "content": "Cześć"}]},
                )

        self.assertEqual(response.status_code, 200)
        self.assertIs(runtime.calls[0][1], runtime.generation)
        self.assertEqual(runtime.generation, GenerationConfig(6, 0.0, 3))

    def test_chat_validates_messages_generation_fields_and_server_token_cap(self):
        runtime = FakeChatRuntime()
        app, _ = self.make_chat_app(runtime, max_allowed_new_tokens=8)
        invalid_requests = (
            {"messages": []},
            {"messages": [{"role": "user", "content": ""}]},
            {"messages": [{"role": "system", "content": "unsupported"}]},
            {"messages": [{"role": "assistant", "content": "last assistant"}]},
            {
                "messages": [{"role": "user", "content": "hello"}],
                "generation": {"seed": 1},
            },
            {
                "messages": [{"role": "user", "content": "hello"}],
                "generation": {"temperature": -1},
            },
            {
                "messages": [{"role": "user", "content": "hello"}],
                "generation": {"max_new_tokens": 9},
            },
        )
        with mock.patch(
            "minigpt.api.app.InferenceRuntime.from_checkpoint",
            return_value=runtime,
        ):
            with TestClient(app) as client:
                responses = [
                    client.post("/api/chat", json=invalid)
                    for invalid in invalid_requests
                ]

        self.assertTrue(all(response.status_code == 422 for response in responses))
        self.assertEqual(runtime.calls, [])

    def test_chat_accepts_active_token_limit_and_rejects_one_above(self):
        runtime = FakeChatRuntime()
        app, _ = self.make_chat_app(runtime, max_allowed_new_tokens=8)
        with mock.patch(
            "minigpt.api.app.InferenceRuntime.from_checkpoint",
            return_value=runtime,
        ):
            with TestClient(app) as client:
                at_limit = client.post(
                    "/api/chat",
                    json={
                        "messages": [{"role": "user", "content": "hello"}],
                        "generation": {"max_new_tokens": 8},
                    },
                )
                over_limit = client.post(
                    "/api/chat",
                    json={
                        "messages": [{"role": "user", "content": "hello"}],
                        "generation": {"max_new_tokens": 9},
                    },
                )

        self.assertEqual(at_limit.status_code, 200)
        self.assertEqual(over_limit.status_code, 422)
        self.assertEqual(len(runtime.calls), 1)
        self.assertEqual(runtime.calls[0][1].max_new_tokens, 8)

    def test_chat_body_limit_returns_readable_413(self):
        runtime = FakeChatRuntime()
        app, _ = self.make_chat_app(runtime)
        body = json.dumps(
            {"messages": [{"role": "user", "content": "x" * MAX_REQUEST_BODY_BYTES}]}
        ).encode("utf-8")
        with mock.patch(
            "minigpt.api.app.InferenceRuntime.from_checkpoint",
            return_value=runtime,
        ):
            with TestClient(app) as client:
                response = client.post(
                    "/api/chat",
                    content=body,
                    headers={"Content-Type": "application/json"},
                )

        self.assertGreater(len(body), MAX_REQUEST_BODY_BYTES)
        self.assertEqual(response.status_code, 413)
        self.assertEqual(
            response.json(),
            {
                "detail": (
                    "Request body exceeds the maximum allowed size "
                    f"of {MAX_REQUEST_BODY_BYTES} bytes."
                )
            },
        )
        self.assertEqual(runtime.calls, [])

    def test_request_body_limit_also_covers_conversation_management_routes(self):
        app, runtime = self.make_conversation_app()
        oversized_body = json.dumps(
            {"title": "x" * MAX_REQUEST_BODY_BYTES}
        ).encode("utf-8")
        with mock.patch(
            "minigpt.api.app.InferenceRuntime.from_checkpoint",
            return_value=runtime,
        ):
            with TestClient(app) as client:
                rejected = client.post(
                    "/api/conversations",
                    content=oversized_body,
                    headers={"Content-Type": "application/json"},
                )
                listing = client.get("/api/conversations")

        self.assertEqual(rejected.status_code, 413)
        self.assertEqual(listing.status_code, 200)
        self.assertEqual(listing.json(), {"data": []})

    def test_chat_message_and_history_limits_at_api_boundaries(self):
        runtime = FakeChatRuntime(context_length=MAX_MESSAGE_LENGTH + 128)
        app, _ = self.make_chat_app(runtime)
        at_message_limit = {
            "messages": [{"role": "user", "content": "x" * MAX_MESSAGE_LENGTH}]
        }
        over_message_limit = {
            "messages": [
                {"role": "user", "content": "x" * (MAX_MESSAGE_LENGTH + 1)}
            ]
        }
        at_history_limit = {
            "messages": [
                {
                    "role": "user" if index % 2 == 0 else "assistant",
                    "content": "x",
                }
                for index in range(MAX_CHAT_HISTORY_MESSAGES)
            ]
        }
        over_history_limit = {
            "messages": at_history_limit["messages"]
            + [{"role": "assistant", "content": "x"}]
        }

        with mock.patch(
            "minigpt.api.app.InferenceRuntime.from_checkpoint",
            return_value=runtime,
        ):
            with TestClient(app) as client:
                accepted_message = client.post("/api/chat", json=at_message_limit)
                rejected_message = client.post("/api/chat", json=over_message_limit)
                accepted_history = client.post("/api/chat", json=at_history_limit)
                rejected_history = client.post("/api/chat", json=over_history_limit)

        self.assertEqual(accepted_message.status_code, 200)
        self.assertEqual(rejected_message.status_code, 422)
        self.assertEqual(accepted_history.status_code, 200)
        self.assertEqual(rejected_history.status_code, 422)
        self.assertIn("4096", rejected_message.text)
        self.assertIn(str(MAX_CHAT_HISTORY_MESSAGES), rejected_history.text)
        self.assertEqual(len(runtime.calls), 2)

    def test_saved_chat_message_limit_at_boundary_and_overflow(self):
        runtime = FakeChatRuntime(context_length=MAX_MESSAGE_LENGTH + 128)
        app, _ = self.make_conversation_app(runtime)
        with mock.patch(
            "minigpt.api.app.InferenceRuntime.from_checkpoint",
            return_value=runtime,
        ):
            with TestClient(app) as client:
                conversation_id = client.post(
                    "/api/conversations", json={}
                ).json()["id"]
                accepted = client.post(
                    f"/api/conversations/{conversation_id}/chat",
                    json={"message": "x" * MAX_MESSAGE_LENGTH},
                )
                rejected = client.post(
                    f"/api/conversations/{conversation_id}/chat",
                    json={"message": "x" * (MAX_MESSAGE_LENGTH + 1)},
                )

        self.assertEqual(accepted.status_code, 200)
        self.assertEqual(rejected.status_code, 422)
        self.assertIn("4096", rejected.text)
        self.assertEqual(len(runtime.calls), 1)

    def test_chat_trims_old_complete_turns_but_rejects_long_current_message(self):
        runtime = FakeChatRuntime(context_length=55)
        app, _ = self.make_chat_app(runtime)
        with mock.patch(
            "minigpt.api.app.InferenceRuntime.from_checkpoint",
            return_value=runtime,
        ):
            with TestClient(app) as client:
                trimmed = client.post(
                    "/api/chat",
                    json={
                        "messages": [
                            {"role": "user", "content": "one"},
                            {"role": "assistant", "content": "first"},
                            {"role": "user", "content": "two"},
                        ]
                    },
                )
                too_long = client.post(
                    "/api/chat",
                    json={
                        "messages": [
                            {"role": "user", "content": "x" * 100},
                        ]
                    },
                )

        self.assertEqual(trimmed.status_code, 200)
        self.assertEqual(runtime.calls[0][0], format_history([["two", None]]))
        self.assertEqual(too_long.status_code, 413)
        self.assertEqual(len(runtime.calls), 1)

    def test_chat_returns_503_without_runtime_and_generic_500_on_generation_error(self):
        app, _ = self.make_chat_app(FakeChatRuntime())
        with mock.patch(
            "minigpt.api.app.InferenceRuntime.from_checkpoint",
            return_value=FakeChatRuntime(),
        ):
            with TestClient(app) as client:
                app.state.runtime = None
                unavailable = client.post(
                    "/api/chat",
                    json={"messages": [{"role": "user", "content": "hello"}]},
                )
        self.assertEqual(unavailable.status_code, 503)

        failing_runtime = FakeChatRuntime(
            failure=RuntimeError("private/checkpoint/path internal details")
        )
        app, _ = self.make_chat_app(failing_runtime)
        with mock.patch(
            "minigpt.api.app.InferenceRuntime.from_checkpoint",
            return_value=failing_runtime,
        ), mock.patch("minigpt.api.app.logger.exception") as log_error:
            with TestClient(app) as client:
                failed = client.post(
                    "/api/chat",
                    json={"messages": [{"role": "user", "content": "hello"}]},
                )

        self.assertEqual(failed.status_code, 500)
        self.assertEqual(failed.json(), {"detail": "Text generation failed"})
        self.assertNotIn("private", failed.text)
        log_error.assert_called_once()

    def test_chat_recovers_after_generation_error_and_keeps_default_config(self):
        runtime = FakeChatRuntime(
            failure=RuntimeError("temporary failure with private details")
        )
        app, settings = self.make_chat_app(runtime)
        with (
            mock.patch(
                "minigpt.api.app.InferenceRuntime.from_checkpoint",
                return_value=runtime,
            ),
            mock.patch("minigpt.api.app.logger.exception"),
        ):
            with TestClient(app) as client:
                failed = client.post(
                    "/api/chat",
                    json={
                        "messages": [{"role": "user", "content": "first"}],
                        "generation": {"temperature": 0.8, "max_new_tokens": 3},
                    },
                )
                runtime.failure = None
                succeeded = client.post(
                    "/api/chat",
                    json={"messages": [{"role": "user", "content": "second"}]},
                )

        self.assertEqual(failed.status_code, 500)
        self.assertEqual(succeeded.status_code, 200)
        self.assertEqual(succeeded.json()["message"]["content"], "test answer")
        self.assertEqual(runtime.generation, GenerationConfig(6, 0.0, 3))
        self.assertEqual(settings.generation, GenerationConfig(6, 0.0, 3))
        self.assertEqual(runtime.calls[0][1], GenerationConfig(3, 0.8, 3))
        self.assertIs(runtime.calls[1][1], runtime.generation)

    def make_conversation_app(self, runtime=None, *, context_length=512):
        runtime = runtime or FakeChatRuntime(context_length=context_length)
        app = create_app(self.make_settings())
        return app, runtime

    def test_conversation_endpoints_create_list_read_update_delete_and_404(self):
        app, runtime = self.make_conversation_app()
        with mock.patch(
            "minigpt.api.app.InferenceRuntime.from_checkpoint",
            return_value=runtime,
        ):
            with TestClient(app) as client:
                created = client.post("/api/conversations")
                self.assertEqual(created.status_code, 201)
                self.assertEqual(created.json()["title"], "Nowa rozmowa")
                conversation_id = created.json()["id"]

                named = client.post(
                    "/api/conversations", json={"title": "Moja rozmowa"}
                )
                self.assertEqual(named.status_code, 201)
                named_id = named.json()["id"]

                turn = client.post(
                    f"/api/conversations/{conversation_id}/chat",
                    json={"message": "Cześć"},
                )
                self.assertEqual(turn.status_code, 200)
                listing = client.get("/api/conversations")
                self.assertEqual(listing.status_code, 200)
                self.assertEqual(
                    [item["id"] for item in listing.json()["data"]],
                    [conversation_id, named_id],
                )

                detail = client.get(f"/api/conversations/{conversation_id}")
                self.assertEqual(detail.status_code, 200)
                self.assertEqual(detail.json()["title"], "Nowa rozmowa")
                self.assertEqual(
                    [item["role"] for item in detail.json()["messages"]],
                    ["user", "assistant"],
                )
                self.assertNotIn("database_path", detail.text)
                self.assertNotIn("api.sqlite3", detail.text)

                renamed = client.patch(
                    f"/api/conversations/{conversation_id}",
                    json={"title": "Zmieniony tytuł"},
                )
                self.assertEqual(renamed.status_code, 200)
                self.assertEqual(renamed.json()["title"], "Zmieniony tytuł")

                deleted = client.delete(f"/api/conversations/{named_id}")
                self.assertEqual(deleted.status_code, 204)
                missing_get = client.get(f"/api/conversations/{named_id}")
                missing_patch = client.patch(
                    f"/api/conversations/{named_id}",
                    json={"title": "missing"},
                )
                missing_delete = client.delete(f"/api/conversations/{named_id}")
                missing_chat = client.post(
                    f"/api/conversations/{named_id}/chat",
                    json={"message": "hello"},
                )

        self.assertEqual(missing_get.status_code, 404)
        self.assertEqual(missing_patch.status_code, 404)
        self.assertEqual(missing_delete.status_code, 404)
        self.assertEqual(missing_chat.status_code, 404)

    def test_saved_chat_persists_pairs_and_passes_previous_turn_as_context(self):
        app, runtime = self.make_conversation_app()
        with mock.patch(
            "minigpt.api.app.InferenceRuntime.from_checkpoint",
            return_value=runtime,
        ):
            with TestClient(app) as client:
                conversation = client.post("/api/conversations", json={}).json()
                conversation_id = conversation["id"]
                first = client.post(
                    f"/api/conversations/{conversation_id}/chat",
                    json={"message": "Cześć"},
                )
                second = client.post(
                    f"/api/conversations/{conversation_id}/chat",
                    json={
                        "message": "Pamiętasz poprzednią odpowiedź?",
                        "generation": {"temperature": 0.4, "max_new_tokens": 5},
                    },
                )
                detail = client.get(f"/api/conversations/{conversation_id}")

        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(second.json()["user_message"]["content"], "Pamiętasz poprzednią odpowiedź?")
        self.assertEqual(second.json()["assistant_message"]["content"], "test answer")
        self.assertEqual(
            [message["role"] for message in detail.json()["messages"]],
            ["user", "assistant", "user", "assistant"],
        )
        self.assertEqual(
            runtime.calls[1][0],
            format_history(
                [["Cześć", "test answer"], ["Pamiętasz poprzednią odpowiedź?", None]]
            ),
        )
        self.assertEqual(
            runtime.calls[1][1],
            GenerationConfig(max_new_tokens=5, temperature=0.4, top_k=3),
        )

    def test_saved_chat_generation_error_and_context_limit_do_not_save_messages(self):
        runtime = FakeChatRuntime(failure=RuntimeError("private model details"))
        app, _ = self.make_conversation_app(runtime)
        with (
            mock.patch(
                "minigpt.api.app.InferenceRuntime.from_checkpoint",
                return_value=runtime,
            ),
            mock.patch("minigpt.api.app.logger.exception"),
        ):
            with TestClient(app) as client:
                conversation = client.post("/api/conversations", json={}).json()
                conversation_id = conversation["id"]
                failed = client.post(
                    f"/api/conversations/{conversation_id}/chat",
                    json={"message": "Nie zapisuj mnie bez odpowiedzi"},
                )
                detail_after_failure = client.get(
                    f"/api/conversations/{conversation_id}"
                )
                runtime.failure = None
                runtime.info = {**runtime.info, "context_length": 30}
                too_long = client.post(
                    f"/api/conversations/{conversation_id}/chat",
                    json={"message": "x" * 80},
                )
                detail_after_limit = client.get(
                    f"/api/conversations/{conversation_id}"
                )

        self.assertEqual(failed.status_code, 500)
        self.assertEqual(detail_after_failure.json()["messages"], [])
        self.assertEqual(too_long.status_code, 413)
        self.assertEqual(detail_after_limit.json()["messages"], [])

    def test_saved_chat_reports_conflict_without_partial_pair(self):
        app, runtime = self.make_conversation_app()
        with mock.patch(
            "minigpt.api.app.InferenceRuntime.from_checkpoint",
            return_value=runtime,
        ), mock.patch.object(
            ConversationStore,
            "add_message_pair",
            side_effect=ConcurrentConversationUpdateError("stale history"),
        ):
            with TestClient(app) as client:
                conversation_id = client.post(
                    "/api/conversations", json={}
                ).json()["id"]
                conflict = client.post(
                    f"/api/conversations/{conversation_id}/chat",
                    json={"message": "Moja wiadomość"},
                )
                detail = client.get(
                    f"/api/conversations/{conversation_id}"
                ).json()

        self.assertEqual(conflict.status_code, 409)
        self.assertEqual(detail["messages"], [])

    def test_concurrent_saved_turns_use_serialized_up_to_date_history(self):
        runtime = BlockingChatRuntime()
        app, _ = self.make_conversation_app(runtime)
        with mock.patch(
            "minigpt.api.app.InferenceRuntime.from_checkpoint",
            return_value=runtime,
        ):
            with TestClient(app) as client:
                conversation_id = client.post(
                    "/api/conversations", json={}
                ).json()["id"]
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    first = pool.submit(
                        client.post,
                        f"/api/conversations/{conversation_id}/chat",
                        json={"message": "pierwsze pytanie"},
                    )
                    self.assertTrue(runtime.started.wait(timeout=2))
                    second = pool.submit(
                        client.post,
                        f"/api/conversations/{conversation_id}/chat",
                        json={"message": "drugie pytanie"},
                    )
                    self.assertFalse(runtime.second_started.wait(timeout=0.05))
                    runtime.release.set()
                    first_response = first.result(timeout=5)
                    second_response = second.result(timeout=5)
                    detail = client.get(
                        f"/api/conversations/{conversation_id}"
                    ).json()

        self.assertEqual(first_response.status_code, 200)
        self.assertEqual(second_response.status_code, 200)
        self.assertEqual(runtime.max_active, 1)
        self.assertEqual(
            runtime.calls[1][0],
            format_history(
                [["pierwsze pytanie", "answer-1"], ["drugie pytanie", None]]
            ),
        )
        self.assertEqual(
            [message["content"] for message in detail["messages"]],
            ["pierwsze pytanie", "answer-1", "drugie pytanie", "answer-2"],
        )

    def test_chat_trims_long_history_and_keeps_recent_complete_turns(self):
        runtime = FakeChatRuntime(context_length=140)
        app, _ = self.make_chat_app(runtime)
        messages = []
        for index in range(8):
            messages.extend(
                [
                    {"role": "user", "content": f"old user turn {index}"},
                    {"role": "assistant", "content": f"old answer {index}"},
                ]
            )
        messages.append({"role": "user", "content": "latest question"})

        with mock.patch(
            "minigpt.api.app.InferenceRuntime.from_checkpoint",
            return_value=runtime,
        ):
            with TestClient(app) as client:
                response = client.post("/api/chat", json={"messages": messages})

        self.assertEqual(response.status_code, 200)
        prompt = runtime.calls[0][0]
        self.assertLessEqual(len(prompt), runtime.info["context_length"])
        self.assertIn("latest question", prompt)
        self.assertNotIn("old user turn 0", prompt)

    def test_concurrent_chat_requests_are_serialized_without_mixing_results(self):
        runtime = InferenceRuntime(
            RuntimeModel(), RuntimeTokenizer(), "unused-checkpoint", "cpu",
            GenerationConfig(max_new_tokens=5, temperature=0.0, top_k=3),
        )
        app, settings = self.make_chat_app(runtime)
        active = 0
        maximum_active = 0
        active_lock = threading.Lock()
        generation_calls = []

        def controlled_generate(model, tokenizer, prompt, **kwargs):
            nonlocal active, maximum_active
            with active_lock:
                active += 1
                maximum_active = max(maximum_active, active)
                generation_calls.append((prompt, kwargs))
            time.sleep(0.04)
            with active_lock:
                active -= 1
            return prompt + " reply:" + prompt[-12:]

        payloads = [
            {
                "messages": [{"role": "user", "content": f"question-{i}"}],
                "generation": {
                    "max_new_tokens": i + 1,
                    "temperature": i / 10,
                    "top_k": i + 1,
                },
            }
            for i in range(4)
        ]
        with mock.patch.object(
            inference_module, "generate", side_effect=controlled_generate
        ), mock.patch(
            "minigpt.api.app.InferenceRuntime.from_checkpoint",
            return_value=runtime,
        ):
            with TestClient(app) as client:
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                    responses = list(
                        pool.map(lambda payload: client.post("/api/chat", json=payload), payloads)
                    )

        self.assertTrue(all(response.status_code == 200 for response in responses))
        for index, response in enumerate(responses):
            self.assertEqual(
                response.json()["message"]["content"],
                "reply:" + format_history([[f"question-{index}", None]])[-12:],
            )
        self.assertEqual(maximum_active, 1)
        self.assertEqual(len(generation_calls), 4)
        self.assertEqual(
            sorted(call[1]["max_new_tokens"] for call in generation_calls),
            [1, 2, 3, 4],
        )
        self.assertEqual(runtime.generation, GenerationConfig(5, 0.0, 3))
        self.assertEqual(settings.generation, GenerationConfig(6, 0.0, 3))

    def test_chat_endpoints_share_bounded_generation_queue_and_return_429(self):
        runtime = InferenceRuntime(
            RuntimeModel(), RuntimeTokenizer(), "unused-checkpoint", "cpu",
            GenerationConfig(max_new_tokens=5, temperature=0.0, top_k=3),
        )
        app, _ = self.make_chat_app(runtime)
        generation_started = threading.Event()
        release_generation = threading.Event()
        generation_lock = threading.Lock()
        generation_count = 0

        def controlled_generate(model, tokenizer, prompt, **kwargs):
            nonlocal generation_count
            with generation_lock:
                generation_count += 1
                first = generation_count == 1
            if first:
                generation_started.set()
            if not release_generation.wait(timeout=5):
                raise TimeoutError("test generation was not released")
            return prompt + " shared queue answer"

        with mock.patch.object(
            inference_module, "generate", side_effect=controlled_generate
        ), mock.patch(
            "minigpt.api.app.InferenceRuntime.from_checkpoint",
            return_value=runtime,
        ):
            with TestClient(app) as client:
                conversation_ids = [
                    client.post("/api/conversations", json={}).json()["id"]
                    for _ in range(3)
                ]
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=MAX_QUEUED_GENERATIONS + 2
                ) as pool:
                    active_stateless = pool.submit(
                        client.post,
                        "/api/chat",
                        json={"messages": [{"role": "user", "content": "active"}]},
                    )
                    self.assertTrue(generation_started.wait(timeout=2))

                    queued_requests = [
                        pool.submit(
                            client.post,
                            f"/api/conversations/{conversation_ids[0]}/chat",
                            json={"message": "saved queued"},
                        ),
                        pool.submit(
                            client.post,
                            "/api/chat",
                            json={"messages": [{"role": "user", "content": "stateless queued"}]},
                        ),
                        pool.submit(
                            client.post,
                            f"/api/conversations/{conversation_ids[1]}/chat",
                            json={"message": "second saved queued"},
                        ),
                    ]
                    self.wait_for_queued_generations(runtime, MAX_QUEUED_GENERATIONS)

                    overflow = pool.submit(
                        client.post,
                        f"/api/conversations/{conversation_ids[2]}/chat",
                        json={"message": "too many"},
                    ).result(timeout=3)
                    self.assertEqual(overflow.status_code, 429)
                    self.assertIn("queue is full", overflow.json()["detail"])

                    release_generation.set()
                    accepted_responses = [
                        active_stateless.result(timeout=5),
                        *[future.result(timeout=5) for future in queued_requests],
                    ]

        self.assertTrue(all(response.status_code == 200 for response in accepted_responses))
        self.assertEqual(generation_count, MAX_QUEUED_GENERATIONS + 1)
        with runtime._generation_condition:
            self.assertFalse(runtime._generation_active)
            self.assertEqual(len(runtime._generation_waiters), 0)

    def test_request_validation_and_context_errors_do_not_leak_generation_slots(self):
        runtime = InferenceRuntime(
            RuntimeModel(), RuntimeTokenizer(), "unused-checkpoint", "cpu",
            GenerationConfig(max_new_tokens=5, temperature=0.0, top_k=3),
        )
        runtime.model.context_length = 8
        app, _ = self.make_conversation_app(runtime)

        with (
            mock.patch.object(
                inference_module,
                "generate",
                side_effect=lambda model, tokenizer, prompt, **kwargs: prompt + " response",
            ),
            mock.patch(
                "minigpt.api.app.InferenceRuntime.from_checkpoint",
                return_value=runtime,
            ),
        ):
            with TestClient(app) as client:
                conversation_id = client.post("/api/conversations", json={}).json()["id"]
                context_error = client.post(
                    f"/api/conversations/{conversation_id}/chat",
                    json={"message": "this cannot fit"},
                )
                runtime.model.context_length = 512
                invalid_message = client.post(
                    f"/api/conversations/{conversation_id}/chat",
                    json={"message": "   "},
                )
                invalid_generation = client.post(
                    f"/api/conversations/{conversation_id}/chat",
                    json={
                        "message": "valid request",
                        "generation": {"max_new_tokens": HARD_MAX_NEW_TOKENS + 1},
                    },
                )

                with runtime._generation_condition:
                    self.assertFalse(runtime._generation_active)
                    self.assertEqual(len(runtime._generation_waiters), 0)

                recovered = client.post(
                    f"/api/conversations/{conversation_id}/chat",
                    json={"message": "valid request"},
                )

        self.assertEqual(context_error.status_code, 413)
        self.assertEqual(invalid_message.status_code, 422)
        self.assertEqual(invalid_generation.status_code, 422)
        self.assertEqual(recovered.status_code, 200)
        self.assertEqual(
            set(recovered.json()),
            {"conversation_id", "user_message", "assistant_message"},
        )
        with runtime._generation_condition:
            self.assertFalse(runtime._generation_active)
            self.assertEqual(len(runtime._generation_waiters), 0)


if __name__ == "__main__":
    unittest.main()
