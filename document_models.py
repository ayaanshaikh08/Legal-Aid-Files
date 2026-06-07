from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class DocumentMetadata:
    document_id: str = ""
    source_file: str = ""
    doc_type: str = ""
    court: str = ""
    year: int = 0
    act_name: str = ""
    language: str = "en"
    page_number: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "document_id": self.document_id,
            "source_file": self.source_file,
            "doc_type": self.doc_type,
            "court": self.court,
            "year": self.year,
            "act_name": self.act_name,
            "language": self.language,
            "page_number": self.page_number,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DocumentMetadata":
        return cls(
            document_id=data.get("document_id", ""),
            source_file=data.get("source_file", ""),
            doc_type=data.get("doc_type", ""),
            court=data.get("court", ""),
            year=data.get("year", 0),
            act_name=data.get("act_name", ""),
            language=data.get("language", "en"),
            page_number=data.get("page_number", 0),
        )


@dataclass(frozen=True)
class Document:
    text: str
    metadata: DocumentMetadata = field(default_factory=DocumentMetadata)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "metadata": self.metadata.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Document":
        return cls(
            text=data.get("text", ""),
            metadata=DocumentMetadata.from_dict(data.get("metadata", {})),
        )


@dataclass
class ChunkMetadata:
    chunk_id: str = ""
    source_file: str = ""
    chunk_index: int = 0
    start_char: int = 0
    end_char: int = 0
    char_count: int = 0
    section_label: str = ""
    court: str = ""
    year: int = 0
    doc_type: str = ""

    def __post_init__(self) -> None:
        if not self.chunk_id:
            self.chunk_id = str(uuid.uuid4())
        if self.char_count == 0 and self.end_char > self.start_char:
            self.char_count = self.end_char - self.start_char

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "source_file": self.source_file,
            "chunk_index": self.chunk_index,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "char_count": self.char_count,
            "section_label": self.section_label,
            "court": self.court,
            "year": self.year,
            "doc_type": self.doc_type,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChunkMetadata":
        return cls(
            chunk_id=data.get("chunk_id", str(uuid.uuid4())),
            source_file=data.get("source_file", ""),
            chunk_index=data.get("chunk_index", 0),
            start_char=data.get("start_char", 0),
            end_char=data.get("end_char", 0),
            char_count=data.get("char_count", 0),
            section_label=data.get("section_label", ""),
            court=data.get("court", ""),
            year=data.get("year", 0),
            doc_type=data.get("doc_type", ""),
        )


@dataclass
class Chunk:
    text: str
    metadata: ChunkMetadata = field(default_factory=ChunkMetadata)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "metadata": self.metadata.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Chunk":
        return cls(
            text=data.get("text", ""),
            metadata=ChunkMetadata.from_dict(data.get("metadata", {})),
        )

    @property
    def char_count(self) -> int:
        return len(self.text)
