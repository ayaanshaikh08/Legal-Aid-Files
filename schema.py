from qdrant_client.models import Distance

COLLECTION_NAME: str = "legal_documents"

VECTOR_SIZE: int = 384

DISTANCE: Distance = Distance.COSINE

PAYLOAD_FIELDS = {
    "source_file": {"type": "keyword", "description": "Original source filename"},
    "doc_type": {"type": "keyword", "description": "Document type (pdf, dta, constitution)"},
    "year": {"type": "integer", "description": "Document year"},
    "court": {"type": "keyword", "description": "Court name"},
    "act_name": {"type": "keyword", "description": "Act name"},
    "section": {"type": "keyword", "description": "Legal section"},
    "chunk_index": {"type": "integer", "description": "Chunk sequence index"},
    "char_count": {"type": "integer", "description": "Character count of chunk text"},
    "source": {"type": "keyword", "description": "Source system identifier"},
    "created_at": {"type": "keyword", "description": "ISO 8601 creation timestamp"},
}

INDEXED_FIELDS: list[str] = [
    "doc_type",
    "year",
    "court",
    "act_name",
    "source",
]
