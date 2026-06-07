import logging
import uuid
from typing import Any, Dict, List

import numpy as np

from app.rag.chunking.chunk_models import Chunk
from app.rag.embeddings.embedding_model import EmbeddingModel

logger = logging.getLogger(__name__)


class EmbeddingPipeline:

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        batch_size: int = 64,
    ):
        self.embedding_model = embedding_model
        self.batch_size = batch_size

    def _generate_id(self) -> str:
        return str(uuid.uuid4())

    def _validate_chunk(self, chunk: Chunk) -> None:
        if not isinstance(chunk, Chunk):
            raise TypeError(f"Expected Chunk, got {type(chunk).__name__}")
        if not chunk.text or not chunk.text.strip():
            raise ValueError("Chunk text is empty")

    def _build_record(
        self, chunk: Chunk, vector: np.ndarray
    ) -> Dict[str, Any]:
        expected_dim = self.embedding_model.dimension
        if vector.shape[0] != expected_dim:
            raise ValueError(
                f"Vector dimension {vector.shape[0]} does not match "
                f"model dimension {expected_dim}"
            )
        return {
            "id": self._generate_id(),
            "vector": vector.tolist(),
            "payload": {
                "text": chunk.text,
                "source_file": chunk.metadata.source_file,
                "chunk_index": chunk.metadata.chunk_index,
                "start_char": chunk.metadata.start_char,
                "end_char": chunk.metadata.end_char,
                "token_count": chunk.metadata.token_count,
                "section_label": chunk.metadata.section_label,
            },
        }

    def process_chunk(self, chunk: Chunk) -> Dict[str, Any]:
        self._validate_chunk(chunk)
        vector = self.embedding_model.embed_text(chunk.text)
        record = self._build_record(chunk, vector)
        logger.debug(
            "Processed chunk: source=%s, index=%d",
            chunk.metadata.source_file,
            chunk.metadata.chunk_index,
        )
        return record

    def process_chunks(
        self, chunks: List[Chunk]
    ) -> List[Dict[str, Any]]:
        if not chunks:
            logger.warning("Received empty chunk list, returning []")
            return []

        for chunk in chunks:
            self._validate_chunk(chunk)

        texts = [chunk.text for chunk in chunks]
        all_vectors = self.embedding_model.embed_batch(texts)

        records = []
        for chunk, vector in zip(chunks, all_vectors):
            records.append(self._build_record(chunk, vector))

        logger.info(
            "Processed %d chunks into embedding records",
            len(records),
        )
        return records
