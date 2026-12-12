from __future__ import annotations

import inspect
import json
import logging
import queue
import threading
import time
from contextlib import asynccontextmanager, contextmanager, nullcontext
from datetime import UTC, datetime
from typing import AsyncIterator

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from minigpt.api.request_limits import RequestBodyLimitMiddleware
from minigpt.api.schemas import (
    AssistantMessage,
    ChatRequest,
    ChatResponse,
    ConversationChatRequest,
    ConversationChatResponse,
    ConversationCreateRequest,
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationResponse,
    ConversationUpdateRequest,
    GenerationDefaults,
    GenerationStats,
    HealthResponse,
    ModelInfo,
    ModelListItem,
    ModelListResponse,
    RatingRequest,
    RatingSummary,
    StoredMessageResponse,
    TokenCounts,
    TokenDetailsResponse,
    UsageResponse,
)
from minigpt.api.settings import AppSettings
from minigpt.conversation import (
    answer_token_details,
    extract_assistant_response,
    fit_history_to_context,
    visible_partial_answer,
)
from minigpt.runtime import (
    GenerationConfig,
    GenerationQueueFullError,
    InferenceRuntime,
)
from minigpt.storage import (
    ConcurrentConversationUpdateError,
    Conversation,
    ConversationNotFoundError,
    ConversationStore,
    Message,
)

logger = logging.getLogger(__name__)
STREAM_MEDIA_TYPE = "application/x-ndjson"


def _generation_request(runtime):
    reserve = getattr(runtime, "generation_request", None)
    return reserve() if callable(reserve) else nullcontext()


class _ConversationLockPool:
    """Serialize complete read/generate/write turns for each conversation."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: dict[str, tuple[threading.Lock, int]] = {}

    @contextmanager
    def hold(self, conversation_id: str):
        with self._guard:
            lock, users = self._locks.get(
                conversation_id, (threading.Lock(), 0)
            )
            self._locks[conversation_id] = (lock, users + 1)
        lock.acquire()
        try:
            yield
        finally:
            lock.release()
            with self._guard:
                current_lock, users = self._locks[conversation_id]
                if users == 1:
                    del self._locks[conversation_id]
                else:
                    self._locks[conversation_id] = (current_lock, users - 1)


class _ActiveTurns:
    """Turns being generated, so that the user can stop them."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._turns: dict[str, list[threading.Event]] = {}

    def start(self, conversation_id: str) -> threading.Event:
        stop = threading.Event()
        with self._guard:
            self._turns.setdefault(conversation_id, []).append(stop)
        return stop

    def finish(self, conversation_id: str, stop: threading.Event) -> None:
        with self._guard:
            turns = self._turns[conversation_id]
            turns.remove(stop)
            if not turns:
                del self._turns[conversation_id]

    def stop(self, conversation_id: str) -> None:
        with self._guard:
            for stop in self._turns.get(conversation_id, ()):
                stop.set()


def _conversation_response(conversation: Conversation) -> ConversationResponse:
    return ConversationResponse(
        id=conversation.id,
        title=conversation.title,
        created_at=conversation.created_at,
        updated_at=conversation.updated_at,
    )


def _message_response(message: Message) -> StoredMessageResponse:
    stats = None
    if message.output_tokens is not None and message.duration_ms is not None:
        stats = GenerationStats(
            output_tokens=message.output_tokens,
            duration_ms=message.duration_ms,
            token_details=message.has_token_details,
        )
    return StoredMessageResponse(
        id=message.id,
        conversation_id=message.conversation_id,
        role=message.role,
        content=message.content,
        created_at=message.created_at,
        stats=stats,
        rating=message.rating,
        correction=message.correction,
    )


def _accepts(function, name: str) -> bool:
    try:
        return name in inspect.signature(function).parameters
    except (TypeError, ValueError):
        return False


def sft_rows(turns) -> list[dict]:
    """Fine-tuning rows from rated answers, as in sft_data/my_sft.jsonl.

    A good answer is taken as it is, a bad one only with its correction.
    Earlier turns go to "history" as context only (minigpt.data.dialogue).
    """
    rows = []
    for earlier, answer in turns:
        text = answer.content if answer.rating == 1 else answer.correction
        if not text or not earlier or earlier[-1].role != "user":
            continue
        row = {"prompt": earlier[-1].content, "answer": text}
        history = _stored_messages_to_history(earlier[:-1])
        if history:
            row["history"] = [[user, reply, False] for user, reply in history if reply]
        rows.append(row)
    return rows


def _fit_prompt(history, runtime) -> str:
    try:
        prompt = fit_history_to_context(
            history,
            runtime.tokenizer,
            runtime.info["context_length"],
        )
    except (KeyError, ValueError, TypeError) as error:
        raise HTTPException(
            status_code=422,
            detail="Messages contain text unsupported by this tokenizer",
        ) from error
    if prompt is None:
        raise HTTPException(
            status_code=413,
            detail="Conversation does not fit within the model context",
        )
    return prompt


def _generation_for_request(request_generation, runtime, app_settings):
    default_generation = runtime.generation
    if request_generation is None:
        return default_generation

    provided = request_generation.model_fields_set

    def option_or_default(name: str, default, *, null_uses_default: bool = True):
        if name not in provided:
            return default
        value = getattr(request_generation, name)
        if value is None and null_uses_default:
            return default
        return value

    try:
        request_generation.validate_server_limit(
            app_settings.max_allowed_new_tokens
        )
        generation = GenerationConfig(
            max_new_tokens=option_or_default(
                "max_new_tokens", default_generation.max_new_tokens
            ),
            temperature=option_or_default(
                "temperature", default_generation.temperature
            ),
            top_k=option_or_default(
                "top_k",
                default_generation.top_k,
                null_uses_default=False,
            ),
            top_p=option_or_default(
                "top_p",
                default_generation.top_p,
                null_uses_default=False,
            ),
            repetition_penalty=default_generation.repetition_penalty,
            effort=option_or_default("effort", default_generation.effort),
        )
        if generation.max_new_tokens > app_settings.max_allowed_new_tokens:
            raise ValueError("max_new_tokens exceeds the server limit")
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return generation


def _run_conversation_turn(
    conversation_id,
    message,
    runtime,
    store,
    conversation_locks,
    generation,
    on_text=None,
    stop=None,
    replace_last_turn=False,
):
    def is_stopped():
        return stop is not None and stop.is_set()

    # Not a standard status: the client asked to stop before any text came.
    stopped_without_text = HTTPException(status_code=499, detail="Generation stopped")
    try:
        with _generation_request(runtime):
            with conversation_locks.hold(conversation_id):
                conversation = store.get_conversation(conversation_id)
                if conversation is None:
                    raise HTTPException(status_code=404, detail="Conversation not found")

                stored = store.get_messages(conversation_id)
                replaced_ids = None
                if replace_last_turn:
                    if (
                        len(stored) < 2
                        or stored[-2].role != "user"
                        or stored[-1].role != "assistant"
                    ):
                        raise HTTPException(
                            status_code=409,
                            detail="The conversation has no answered turn to replace",
                        )
                    replaced_ids = (stored[-2].id, stored[-1].id)
                    stored = stored[:-2]
                history = _stored_messages_to_history(stored)
                history.append([message, None])
                prompt = _fit_prompt(history, runtime)
                if is_stopped():
                    # Stopped while waiting in the queue.
                    raise stopped_without_text

                trace = [] if _accepts(runtime.generate_text, "trace") else None
                try:
                    started = time.perf_counter()
                    generated_text = runtime.generate_text(
                        prompt,
                        generation=generation,
                        **({} if on_text is None else {"on_text": on_text}),
                        **({} if trace is None else {"trace": trace}),
                    )
                    duration_ms = round((time.perf_counter() - started) * 1000)
                    answer = extract_assistant_response(generated_text, prompt)
                    if is_stopped():
                        # May be cut in the middle of a character.
                        answer = visible_partial_answer(answer)
                        if not answer:
                            raise stopped_without_text
                    if not answer:
                        raise ValueError("Model returned an empty response")
                except (GenerationQueueFullError, HTTPException):
                    raise
                except Exception as error:
                    logger.exception("Conversation generation failed")
                    raise HTTPException(
                        status_code=500,
                        detail="Text generation failed",
                    ) from error

                try:
                    if replaced_ids is None:
                        user_message, assistant_message = store.add_message_pair(
                            conversation_id,
                            message,
                            answer,
                            expected_updated_at=conversation.updated_at,
                        )
                    else:
                        user_message, assistant_message = store.replace_last_pair(
                            conversation_id,
                            replaced_ids,
                            message,
                            answer,
                            expected_updated_at=conversation.updated_at,
                        )
                except ConcurrentConversationUpdateError as error:
                    raise HTTPException(
                        status_code=409,
                        detail="Conversation changed while generating; retry the request",
                    ) from error
                except ConversationNotFoundError as error:
                    raise HTTPException(
                        status_code=404,
                        detail="Conversation not found",
                    ) from error
                except Exception as error:
                    logger.exception("Conversation persistence failed")
                    raise HTTPException(
                        status_code=500,
                        detail="Could not save conversation turn",
                    ) from error

                output_tokens = len(trace) if trace else len(
                    runtime.tokenizer.encode(generated_text[len(prompt):])
                )
                try:
                    store.record_usage(
                        conversation_id,
                        len(runtime.tokenizer.encode(prompt)),
                        output_tokens,
                    )
                except Exception:
                    # The turn is saved; a wrong counter must not fail it.
                    logger.exception("Token usage could not be recorded")
                try:
                    details = None
                    if trace:
                        details = answer_token_details(runtime.tokenizer, trace, answer)
                    store.record_message_stats(
                        assistant_message.id, output_tokens, duration_ms, details
                    )
                    assistant_message = store.get_message(assistant_message.id) or assistant_message
                except Exception:
                    # Only informative, like the token counter.
                    logger.exception("Answer statistics could not be recorded")
    except GenerationQueueFullError as error:
        raise HTTPException(status_code=429, detail=str(error)) from error

    return ConversationChatResponse(
        conversation_id=conversation_id,
        user_message=_message_response(user_message),
        assistant_message=_message_response(assistant_message),
    )


def _stream_turn(run_turn, stop, on_finish):
    """Run a turn in a thread and send its text as JSON lines while it grows.

    Lines: {"type": "delta", "text": ...}, then one {"type": "done", ...} with
    the usual response, or {"type": "error", "status": ..., "detail": ...}.
    Errors before the first text are ordinary HTTP errors. The turn finishes
    and is saved even if the client goes away. Setting ``stop`` ends the answer
    early; what was written so far is saved as usual.
    """
    events = queue.SimpleQueue()
    sent = ""

    def on_text(text: str) -> bool:
        nonlocal sent
        visible = visible_partial_answer(text)
        if len(visible) > len(sent) and visible.startswith(sent):
            events.put(("delta", visible[len(sent):]))
            sent = visible
        return stop.is_set()

    def work() -> None:
        try:
            events.put(("done", run_turn(on_text=on_text, stop=stop)))
        except HTTPException as error:
            events.put(("error", error))
        except Exception:
            logger.exception("Streaming conversation turn failed")
            events.put(("error", HTTPException(500, "Text generation failed")))
        finally:
            on_finish()

    threading.Thread(target=work, daemon=True).start()
    first = events.get()
    if first[0] == "error":
        raise first[1]

    def lines():
        kind, value = first
        while True:
            if kind == "delta":
                event = {"type": "delta", "text": value}
            elif kind == "done":
                event = {"type": "done", **value.model_dump(mode="json")}
            else:
                event = {
                    "type": "error",
                    "status": value.status_code,
                    "detail": value.detail,
                }
            yield json.dumps(event) + "\n"
            if kind != "delta":
                return
            kind, value = events.get()

    return StreamingResponse(
        lines(),
        media_type=STREAM_MEDIA_TYPE,
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


def _stored_messages_to_history(messages: list[Message]):
    history = []
    pending_user = None
    for message in messages:
        if message.role == "user":
            if pending_user is not None:
                history.append([pending_user, None])
            pending_user = message.content
        elif message.role == "assistant" and pending_user is not None:
            history.append([pending_user, message.content])
            pending_user = None
        else:
            raise HTTPException(
                status_code=500,
                detail="Stored conversation has an invalid message sequence",
            )
    if pending_user is not None:
        history.append([pending_user, None])
    return history


def create_app(settings: AppSettings | None = None) -> FastAPI:
    """Create the API application; load its single runtime during startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.runtime = None
        app.state.conversation_store = None
        try:
            app_settings = (
                settings if settings is not None else AppSettings.from_env()
            )
            app.state.settings = app_settings
            app.state.conversation_store = ConversationStore(
                app_settings.database_path
            )
            runtime = InferenceRuntime.from_checkpoint(
                app_settings.checkpoint,
                device=app_settings.device,
                generation=app_settings.generation,
                effort_samples=app_settings.effort_samples,
            )
            app.state.runtime = runtime
            yield
        finally:
            app.state.runtime = None
            app.state.conversation_store = None

    app = FastAPI(title="MiniGPT API", lifespan=lifespan)
    app.add_middleware(RequestBodyLimitMiddleware)
    app.state.settings = settings
    app.state.runtime = None
    app.state.conversation_store = None
    conversation_locks = _ConversationLockPool()
    active_turns = _ActiveTurns()

    @app.get("/api/health", response_model=HealthResponse)
    def health(request: Request):
        runtime = getattr(request.app.state, "runtime", None)
        if runtime is None:
            return JSONResponse(
                status_code=503,
                content={"status": "unavailable", "model_loaded": False},
            )
        return HealthResponse(status="ok", model_loaded=True)

    @app.get("/api/models", response_model=ModelListResponse)
    def list_models(request: Request):
        runtime = getattr(request.app.state, "runtime", None)
        app_settings = getattr(request.app.state, "settings", None)
        if runtime is None or app_settings is None:
            raise HTTPException(status_code=503, detail="Model runtime is unavailable")
        return ModelListResponse(data=[ModelListItem(id=app_settings.model_id)])

    @app.get("/api/models/{model_id}", response_model=ModelInfo)
    def get_model(model_id: str, request: Request):
        runtime = getattr(request.app.state, "runtime", None)
        app_settings = getattr(request.app.state, "settings", None)
        if runtime is None or app_settings is None:
            raise HTTPException(status_code=503, detail="Model runtime is unavailable")
        if model_id != app_settings.model_id:
            raise HTTPException(status_code=404, detail="Model not found")

        info = runtime.info
        return ModelInfo(
            id=app_settings.model_id,
            context_length=info["context_length"],
            vocab_size=info["vocab_size"],
            parameter_count=info["parameter_count"],
            tokenizer_type=info["tokenizer_type"],
            device=info["device"],
            generation_defaults=GenerationDefaults(
                max_new_tokens=app_settings.max_new_tokens,
                temperature=app_settings.temperature,
                top_k=app_settings.top_k,
                top_p=app_settings.top_p,
                effort=app_settings.effort,
                effort_samples=app_settings.effort_samples,
                max_allowed_new_tokens=app_settings.max_allowed_new_tokens,
            ),
        )

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(body: ChatRequest, request: Request):
        runtime = getattr(request.app.state, "runtime", None)
        app_settings = getattr(request.app.state, "settings", None)
        if runtime is None or app_settings is None:
            raise HTTPException(status_code=503, detail="Model runtime is unavailable")

        history = [
            [
                body.messages[index].content,
                (
                    body.messages[index + 1].content
                    if index + 1 < len(body.messages)
                    else None
                ),
            ]
            for index in range(0, len(body.messages), 2)
        ]
        prompt = _fit_prompt(history, runtime)
        generation = _generation_for_request(body.generation, runtime, app_settings)

        try:
            with _generation_request(runtime):
                generated_text = runtime.generate_text(prompt, generation=generation)
                answer = extract_assistant_response(generated_text, prompt)
        except GenerationQueueFullError as error:
            raise HTTPException(status_code=429, detail=str(error)) from error
        except Exception as error:
            logger.exception("Chat generation failed")
            raise HTTPException(
                status_code=500,
                detail="Text generation failed",
            ) from error

        return ChatResponse(
            model=app_settings.model_id,
            message=AssistantMessage(content=answer),
        )

    @app.post(
        "/api/conversations",
        response_model=ConversationResponse,
        status_code=201,
    )
    def create_conversation(
        request: Request,
        body: ConversationCreateRequest = Body(
            default=ConversationCreateRequest()
        ),
    ):
        store = getattr(request.app.state, "conversation_store", None)
        if store is None:
            raise HTTPException(status_code=503, detail="Conversation storage is unavailable")
        conversation = store.create_conversation(body.title)
        return _conversation_response(conversation)

    @app.get("/api/conversations", response_model=ConversationListResponse)
    def list_conversations(request: Request):
        store = getattr(request.app.state, "conversation_store", None)
        if store is None:
            raise HTTPException(status_code=503, detail="Conversation storage is unavailable")
        return ConversationListResponse(
            data=[_conversation_response(item) for item in store.list_conversations()]
        )

    @app.get("/api/usage", response_model=UsageResponse)
    def usage(request: Request):
        store = getattr(request.app.state, "conversation_store", None)
        if store is None:
            raise HTTPException(status_code=503, detail="Conversation storage is unavailable")

        def counts(input_tokens, output_tokens):
            return TokenCounts(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
            )

        used = store.get_usage()
        existing = {item.id for item in store.list_conversations()}
        return UsageResponse(
            total=counts(
                sum(item[0] for item in used.values()),
                sum(item[1] for item in used.values()),
            ),
            conversations={
                key: counts(*value) for key, value in used.items() if key in existing
            },
        )

    @app.get(
        "/api/conversations/{conversation_id}",
        response_model=ConversationDetailResponse,
    )
    def get_conversation(conversation_id: str, request: Request):
        store = getattr(request.app.state, "conversation_store", None)
        if store is None:
            raise HTTPException(status_code=503, detail="Conversation storage is unavailable")
        with conversation_locks.hold(conversation_id):
            conversation, messages = store.get_conversation_with_messages(
                conversation_id
            )
            if conversation is None:
                raise HTTPException(status_code=404, detail="Conversation not found")
            return ConversationDetailResponse(
                **_conversation_response(conversation).model_dump(),
                messages=[_message_response(item) for item in messages],
            )

    @app.patch(
        "/api/conversations/{conversation_id}",
        response_model=ConversationResponse,
    )
    def update_conversation(
        conversation_id: str,
        body: ConversationUpdateRequest,
        request: Request,
    ):
        store = getattr(request.app.state, "conversation_store", None)
        if store is None:
            raise HTTPException(status_code=503, detail="Conversation storage is unavailable")
        with conversation_locks.hold(conversation_id):
            conversation = store.update_title(conversation_id, body.title)
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return _conversation_response(conversation)

    @app.delete("/api/conversations/{conversation_id}", status_code=204)
    def delete_conversation(conversation_id: str, request: Request):
        store = getattr(request.app.state, "conversation_store", None)
        if store is None:
            raise HTTPException(status_code=503, detail="Conversation storage is unavailable")
        with conversation_locks.hold(conversation_id):
            deleted = store.delete_conversation(conversation_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return None

    @app.post(
        "/api/conversations/{conversation_id}/chat",
        response_model=ConversationChatResponse,
    )
    def chat_in_conversation(
        conversation_id: str,
        body: ConversationChatRequest,
        request: Request,
    ):
        runtime = getattr(request.app.state, "runtime", None)
        app_settings = getattr(request.app.state, "settings", None)
        store = getattr(request.app.state, "conversation_store", None)
        if runtime is None or app_settings is None:
            raise HTTPException(status_code=503, detail="Model runtime is unavailable")
        if store is None:
            raise HTTPException(status_code=503, detail="Conversation storage is unavailable")

        generation = _generation_for_request(body.generation, runtime, app_settings)

        def run_turn(**streaming):
            return _run_conversation_turn(
                conversation_id,
                body.message,
                runtime,
                store,
                conversation_locks,
                generation,
                replace_last_turn=body.replace_last_turn,
                **streaming,
            )

        if STREAM_MEDIA_TYPE in request.headers.get("accept", ""):
            stop = active_turns.start(conversation_id)
            return _stream_turn(
                run_turn, stop, lambda: active_turns.finish(conversation_id, stop)
            )
        return run_turn()

    def _store(request: Request) -> ConversationStore:
        store = getattr(request.app.state, "conversation_store", None)
        if store is None:
            raise HTTPException(status_code=503, detail="Conversation storage is unavailable")
        return store

    @app.put("/api/messages/{message_id}/rating", response_model=StoredMessageResponse)
    def rate_message(message_id: int, body: RatingRequest, request: Request):
        """Rate an answer: 1 (good), -1 (bad, optionally corrected) or None."""
        store = _store(request)
        message = store.get_message(message_id)
        if message is None or message.role != "assistant":
            raise HTTPException(status_code=404, detail="Answer not found")
        # No conversation lock: a rating is not a turn, and an answer being
        # written elsewhere in the conversation must not hold it up.
        rated = store.rate_message(
            message_id,
            body.rating,
            body.correction if body.rating == -1 else None,
        )
        if rated is None:
            raise HTTPException(status_code=404, detail="Answer not found")
        return _message_response(rated)

    @app.get("/api/messages/{message_id}/tokens", response_model=TokenDetailsResponse)
    def token_details(message_id: int, request: Request):
        """Every token of an answer with its probability and alternatives."""
        details = _store(request).get_token_details(message_id)
        if details is None:
            raise HTTPException(status_code=404, detail="No token details for this message")
        return TokenDetailsResponse(message_id=message_id, tokens=details)

    @app.get("/api/ratings", response_model=RatingSummary)
    def rating_summary(request: Request):
        turns = _store(request).rated_turns()
        good = sum(1 for _, answer in turns if answer.rating == 1)
        corrected = sum(
            1 for _, answer in turns if answer.rating == -1 and answer.correction
        )
        return RatingSummary(
            good=good,
            bad=len(turns) - good,
            corrected=corrected,
            exportable=len(sft_rows(turns)),
        )

    @app.get("/api/export/sft.jsonl")
    def export_sft(request: Request):
        """Rated answers as fine-tuning rows, one JSON object per line."""
        rows = sft_rows(_store(request).rated_turns())
        body = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        name = f"minigpt_sft_{datetime.now(UTC):%Y%m%d}.jsonl"
        return Response(
            content=body,
            media_type="application/x-ndjson; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{name}"'},
        )

    @app.post("/api/conversations/{conversation_id}/stop", status_code=204)
    def stop_generation(conversation_id: str):
        """End the streamed answer being written; do nothing if there is none."""
        active_turns.stop(conversation_id)
        return None

    return app
