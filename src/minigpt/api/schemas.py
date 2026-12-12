from __future__ import annotations

import numbers
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from minigpt.api.request_limits import MAX_CHAT_HISTORY_MESSAGES, MAX_MESSAGE_LENGTH


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(strict=True, min_length=1, max_length=MAX_MESSAGE_LENGTH)

    @field_validator("content")
    @classmethod
    def content_must_not_be_whitespace(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message content cannot be empty")
        return value


class GenerationOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_new_tokens: int | None = Field(default=None, strict=True, ge=0)
    temperature: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    top_k: int | None = Field(default=None, strict=True, gt=0)
    top_p: float | None = Field(default=None, gt=0, le=1, allow_inf_nan=False)
    # Best-of-N: "low" one answer, "medium"/"high" the best of several.
    effort: Literal["low", "medium", "high"] | None = None

    @field_validator("temperature", mode="before")
    @classmethod
    def temperature_must_be_real(cls, value):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, numbers.Real)
        ):
            raise ValueError("temperature must be a finite non-negative number")
        return value

    @field_validator("top_p", mode="before")
    @classmethod
    def top_p_must_be_real(cls, value):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, numbers.Real)
        ):
            raise ValueError("top_p must be a number in (0, 1] or None")
        return value

    def validate_server_limit(self, maximum: int) -> None:
        """Apply the configured server cap after request model validation."""
        if self.max_new_tokens is not None and self.max_new_tokens > maximum:
            raise ValueError(
                f"max_new_tokens cannot exceed the server limit ({maximum})"
            )


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    messages: list[ChatMessage] = Field(
        min_length=1,
        max_length=MAX_CHAT_HISTORY_MESSAGES,
    )
    generation: GenerationOptions | None = None

    @model_validator(mode="after")
    def conversation_must_end_with_user(self) -> ChatRequest:
        if self.messages[-1].role != "user":
            raise ValueError("conversation must end with a user message")
        for index, message in enumerate(self.messages):
            expected_role = "user" if index % 2 == 0 else "assistant"
            if message.role != expected_role:
                raise ValueError("conversation roles must alternate user and assistant")
        return self


class AssistantMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["assistant"] = "assistant"
    content: str = Field(strict=True)


class ChatResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    message: AssistantMessage


class TokenCounts(BaseModel):
    """Tokens read by the model (prompts with history) and written by it."""

    model_config = ConfigDict(extra="forbid")

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)


class UsageResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total: TokenCounts
    conversations: dict[str, TokenCounts]


class GenerationDefaults(BaseModel):
    """What the server uses for options that a request leaves out."""

    model_config = ConfigDict(extra="forbid")

    max_new_tokens: int
    temperature: float
    top_k: int | None
    top_p: float | None = None
    effort: Literal["low", "medium", "high"] = "low"
    # Answers drawn per effort level.
    effort_samples: dict[str, int] = Field(
        default_factory=lambda: {"low": 1, "medium": 4, "high": 16}
    )
    max_allowed_new_tokens: int


class ModelInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    object: Literal["model"] = "model"
    context_length: int = Field(ge=1)
    vocab_size: int = Field(ge=1)
    parameter_count: int = Field(ge=0)
    tokenizer_type: str
    device: Literal["cpu", "gpu"]
    generation_defaults: GenerationDefaults | None = None


class ModelListItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    object: Literal["model"] = "model"


class ModelListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    data: list[ModelListItem]


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "unavailable"]
    model_loaded: bool


class ConversationCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = "Nowa rozmowa"

    @field_validator("title")
    @classmethod
    def title_must_not_be_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("title cannot be empty")
        return value.strip()


class ConversationUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(strict=True, min_length=1)

    @field_validator("title")
    @classmethod
    def title_must_not_be_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("title cannot be empty")
        return value.strip()


class ConversationChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(
        strict=True,
        min_length=1,
        max_length=MAX_MESSAGE_LENGTH,
    )
    generation: GenerationOptions | None = None
    # Answer the last turn again (or with ``message`` edited) in place of the
    # saved one, instead of adding a new turn.
    replace_last_turn: bool = Field(default=False, strict=True)

    @field_validator("message")
    @classmethod
    def message_must_not_be_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message cannot be empty")
        return value


class ConversationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    created_at: str
    updated_at: str


class GenerationStats(BaseModel):
    """How an answer was generated: its tokens and the time they took."""

    model_config = ConfigDict(extra="forbid")

    output_tokens: int = Field(ge=0)
    duration_ms: int = Field(ge=0)
    # Per-token probabilities can be read at /api/messages/{id}/tokens.
    token_details: bool = False


class StoredMessageResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int
    conversation_id: str
    role: Literal["user", "assistant"]
    content: str
    created_at: str
    # Answers only.
    stats: GenerationStats | None = None
    rating: Literal[1, -1] | None = None
    correction: str | None = None


class RatingRequest(BaseModel):
    """1 (good), -1 (bad) or None (no rating); a bad answer may get a better one."""

    model_config = ConfigDict(extra="forbid")

    rating: Literal[1, -1] | None
    correction: str | None = Field(default=None, max_length=MAX_MESSAGE_LENGTH)


class RatingSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    good: int
    bad: int
    corrected: int
    # Rows the export writes: good answers and corrected bad ones.
    exportable: int


class TokenPiece(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    # None for text the calculator wrote.
    p: float | None
    top: list[tuple[str, float]]


class TokenDetailsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message_id: int
    tokens: list[TokenPiece]


class ConversationDetailResponse(ConversationResponse):
    messages: list[StoredMessageResponse]


class ConversationListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    data: list[ConversationResponse]


class ConversationChatResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conversation_id: str
    user_message: StoredMessageResponse
    assistant_message: StoredMessageResponse
