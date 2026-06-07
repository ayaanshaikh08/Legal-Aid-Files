from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Citation:
    source: str = ""
    page: int = 0
    reference: str = ""
    confidence: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "page": self.page,
            "reference": self.reference,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Citation":
        return cls(
            source=data.get("source", ""),
            page=data.get("page", 0),
            reference=data.get("reference", ""),
            confidence=data.get("confidence", 0.0),
        )


@dataclass
class AnswerResult:
    answer: str = ""
    citations: List[Citation] = field(default_factory=list)
    sources_used: List[str] = field(default_factory=list)
    confidence: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "citations": [c.to_dict() for c in self.citations],
            "sources_used": self.sources_used,
            "confidence": self.confidence,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AnswerResult":
        return cls(
            answer=data.get("answer", ""),
            citations=[
                Citation.from_dict(c) for c in data.get("citations", [])
            ],
            sources_used=data.get("sources_used", []),
            confidence=data.get("confidence", 0.0),
            metadata=data.get("metadata", {}),
        )


@dataclass
class GroundingResult:
    grounded: bool = False
    score: float = 0.0
    flags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "grounded": self.grounded,
            "score": self.score,
            "flags": self.flags,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GroundingResult":
        return cls(
            grounded=data.get("grounded", False),
            score=data.get("score", 0.0),
            flags=data.get("flags", []),
        )


@dataclass
class LegalResponse:
    answer: str = ""
    citations: List[Citation] = field(default_factory=list)
    confidence: float = 0.0
    sources_used: List[str] = field(default_factory=list)
    grounding_score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "citations": [c.to_dict() for c in self.citations],
            "confidence": self.confidence,
            "sources_used": self.sources_used,
            "grounding_score": self.grounding_score,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LegalResponse":
        return cls(
            answer=data.get("answer", ""),
            citations=[
                Citation.from_dict(c) for c in data.get("citations", [])
            ],
            confidence=data.get("confidence", 0.0),
            sources_used=data.get("sources_used", []),
            grounding_score=data.get("grounding_score", 0.0),
        )


@dataclass
class BenchmarkReport:
    retrieval_metrics: Dict[str, float] = field(default_factory=dict)
    generation_metrics: Dict[str, float] = field(default_factory=dict)
    grounding_metrics: Dict[str, float] = field(default_factory=dict)
    overall_score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "retrieval_metrics": self.retrieval_metrics,
            "generation_metrics": self.generation_metrics,
            "grounding_metrics": self.grounding_metrics,
            "overall_score": self.overall_score,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BenchmarkReport":
        return cls(
            retrieval_metrics=data.get("retrieval_metrics", {}),
            generation_metrics=data.get("generation_metrics", {}),
            grounding_metrics=data.get("grounding_metrics", {}),
            overall_score=data.get("overall_score", 0.0),
        )
