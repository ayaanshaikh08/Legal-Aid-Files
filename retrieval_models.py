from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.rag.models.document_models import Chunk


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk": self.chunk.to_dict(),
            "score": self.score,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RetrievedChunk":
        return cls(
            chunk=Chunk.from_dict(data.get("chunk", {})),
            score=data.get("score", 0.0),
        )


@dataclass
class RetrievalResult:
    query: str = ""
    retrieved_chunks: List[RetrievedChunk] = field(default_factory=list)
    retrieval_time: float = 0.0

    def __post_init__(self) -> None:
        if self.retrieval_time == 0.0:
            self.retrieval_time = time.time()

    @property
    def scores(self) -> List[float]:
        return [rc.score for rc in self.retrieved_chunks]

    @property
    def top_chunk(self) -> Optional[RetrievedChunk]:
        return self.retrieved_chunks[0] if self.retrieved_chunks else None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "retrieved_chunks": [rc.to_dict() for rc in self.retrieved_chunks],
            "scores": self.scores,
            "retrieval_time": self.retrieval_time,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RetrievalResult":
        return cls(
            query=data.get("query", ""),
            retrieved_chunks=[
                RetrievedChunk.from_dict(rc)
                for rc in data.get("retrieved_chunks", [])
            ],
            retrieval_time=data.get("retrieval_time", 0.0),
        )


@dataclass
class RetrievalMetrics:
    precision_at_k: float = 0.0
    recall_at_k: float = 0.0
    mrr: float = 0.0
    hit_rate: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        return {
            "precision_at_k": self.precision_at_k,
            "recall_at_k": self.recall_at_k,
            "mrr": self.mrr,
            "hit_rate": self.hit_rate,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, float]) -> "RetrievalMetrics":
        return cls(
            precision_at_k=data.get("precision_at_k", 0.0),
            recall_at_k=data.get("recall_at_k", 0.0),
            mrr=data.get("mrr", 0.0),
            hit_rate=data.get("hit_rate", 0.0),
        )


@dataclass
class EvaluationResult:
    metrics: RetrievalMetrics = field(default_factory=RetrievalMetrics)
    overall_score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metrics": self.metrics.to_dict(),
            "overall_score": self.overall_score,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvaluationResult":
        return cls(
            metrics=RetrievalMetrics.from_dict(data.get("metrics", {})),
            overall_score=data.get("overall_score", 0.0),
        )
