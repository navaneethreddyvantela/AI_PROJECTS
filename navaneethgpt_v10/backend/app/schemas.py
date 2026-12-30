from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=24)
    password: str = Field(min_length=8, max_length=256)

    @field_validator("username")
    @classmethod
    def validate_username(cls, value: str) -> str:
        value = value.strip()
        if not re.fullmatch(r"[A-Za-z0-9_.-]{3,24}", value):
            raise ValueError(
                "Username must be 3–24 characters and use only letters, numbers, dot, underscore, or hyphen."
            )
        return value


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=24)
    password: str = Field(min_length=1, max_length=256)


class UserResponse(BaseModel):
    id: int
    username: str
    created_at: str


class MessageResponse(BaseModel):
    message: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_at: str
    user: UserResponse


class AnalyzeRequest(BaseModel):
    input_text: str = Field(min_length=1, max_length=4000)
    playful_guess: bool = True

    @field_validator("input_text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Input text cannot be blank.")
        return value.strip()


class HistoryCreateRequest(BaseModel):
    analysis_type: str = Field(min_length=1, max_length=80)
    input_text: str = Field(min_length=1, max_length=4000)
    result_text: str = Field(min_length=1, max_length=20000)

    @field_validator("input_text", "result_text", "analysis_type")
    @classmethod
    def strip_nonblank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("This field cannot be blank.")
        return cleaned


class AnalysisResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: int
    user_id: int
    created_at: str
    analysis_type: str
    input_text: str
    result_text: str


class PatternResponse(BaseModel):
    report: dict[str, Any]
    saved_analysis: AnalysisResponse


class AskDocumentsRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    document_ids: list[str] | None = Field(default=None, max_length=50)
    top_k: int = Field(default=6, ge=1, le=10)
    mode: Literal["qa", "compare", "summary"] = "qa"
    conversation_id: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    expected_answer: str | None = Field(default=None, max_length=500)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be blank.")
        return cleaned
