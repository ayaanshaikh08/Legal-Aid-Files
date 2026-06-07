from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class APIRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Search or question text",
        examples=["What are the grounds for divorce under Hindu law?"],
    )
    top_k: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Number of results to return",
    )
    filters: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Metadata filters for search refinement",
        examples=[{"court": "Supreme Court", "year": 2020}],
    )

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("query must not be blank")
        return stripped


class LegalQuestionRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Legal question text",
        examples=["What is the procedure for filing a FIR?"],
    )
    jurisdiction: Optional[str] = Field(
        default=None,
        description="Legal jurisdiction filter",
        examples=["Supreme Court", "High Court"],
    )
    top_k: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Number of supporting documents to retrieve",
    )

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("question must not be blank")
        return stripped


class CaseAnalysisRequest(BaseModel):
    case_text: str = Field(
        ...,
        min_length=10,
        max_length=50000,
        description="Full text of the case for similarity analysis",
        examples=["The appellant contends that the trial court erred in ..."],
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Number of similar cases to retrieve",
    )

    @field_validator("case_text")
    @classmethod
    def case_text_not_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("case_text must not be blank")
        return stripped


class ConstitutionRequest(BaseModel):
    article: Optional[str] = Field(
        default=None,
        description="Specific constitutional article number",
        examples=["Article 21", "Article 14"],
    )
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Question about constitutional provisions",
        examples=["What does Article 21 guarantee?"],
    )

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("question must not be blank")
        return stripped


class APIResponse(BaseModel):
    success: bool = Field(
        default=True,
        description="Indicates whether the request succeeded",
    )
    message: str = Field(
        default="",
        description="Human-readable status message",
    )
    data: Optional[Any] = Field(
        default=None,
        description="Response payload",
    )


class ErrorResponse(BaseModel):
    success: bool = Field(
        default=False,
        description="Always false for error responses",
    )
    error_code: str = Field(
        ...,
        description="Machine-readable error identifier",
        examples=["NOT_FOUND", "VALIDATION_ERROR", "INTERNAL_ERROR"],
    )
    message: str = Field(
        ...,
        description="Human-readable error description",
        examples=["The requested resource was not found"],
    )
