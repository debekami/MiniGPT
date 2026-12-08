from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from contextlib import contextmanager
from contextlib import nullcontext
import threading
from typing import AsyncIterator

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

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
    HealthResponse,
    ModelInfo,
    ModelListItem,
    ModelListResponse,
    StoredMessageResponse,
)
from minigpt.api.settings import AppSettings
from minigpt.api.request_limits import RequestBodyLimitMiddleware
from minigpt.conversation import extract_assistant_response, fit_history_to_context
from minigpt.runtime import (
    GenerationConfig,
    GenerationQueueFullError,
    InferenceRuntime,
)
from minigpt.storage import (
    Conversation,
    ConcurrentConversationUpdateError,
    ConversationNotFoundError,
    ConversationStore,
    Message,
)


logger = logging.getLogger(__name__)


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


def _conversation_response(conversation: Conversation) -> ConversationResponse:
    return ConversationResponse(
        id=conversation.id,
        title=conversation.title,
        created_at=conversation.created_at,
        updated_at=conversation.updated_at,
    )


def _message_response(message: Message) -> StoredMessageResponse:
    return StoredMessageResponse(
        id=message.id,
        conversation_id=message.conversation_id,
        role=message.role,
        content=message.content,
        created_at=message.created_at,
    )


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
        )
        if generation.max_new_tokens > app_settings.max_allowed_new_tokens:
            raise ValueError("max_new_tokens exceeds the server limit")
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return generation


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
        try:
            with _generation_request(runtime):
                with conversation_locks.hold(conversation_id):
                    conversation = store.get_conversation(conversation_id)
                    if conversation is None:
                        raise HTTPException(status_code=404, detail="Conversation not found")

                    history = _stored_messages_to_history(store.get_messages(conversation_id))
                    history.append([body.message, None])
                    prompt = _fit_prompt(history, runtime)

                    try:
                        generated_text = runtime.generate_text(prompt, generation=generation)
                        answer = extract_assistant_response(generated_text, prompt)
                        if not answer:
                            raise ValueError("Model returned an empty response")
                    except GenerationQueueFullError:
                        raise
                    except Exception as error:
                        logger.exception("Conversation generation failed")
                        raise HTTPException(
                            status_code=500,
                            detail="Text generation failed",
                        ) from error

                    try:
                        user_message, assistant_message = store.add_message_pair(
                            conversation_id,
                            body.message,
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
        except GenerationQueueFullError as error:
            raise HTTPException(status_code=429, detail=str(error)) from error

        return ConversationChatResponse(
            conversation_id=conversation_id,
            user_message=_message_response(user_message),
            assistant_message=_message_response(assistant_message),
        )

    return app
