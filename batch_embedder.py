import logging
from typing import Generator, List, Optional

import numpy as np
from tqdm import tqdm

from app.rag.embeddings.embedding_model import EmbeddingModel

logger = logging.getLogger(__name__)


class BatchEmbedder:

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        batch_size: int = 64,
    ):
        self.embedding_model = embedding_model
        self.batch_size = batch_size

    def embed_batches(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
        show_progress: bool = True,
    ) -> Generator[np.ndarray, None, None]:
        if not texts:
            logger.warning("embed_batches called with empty text list")
            return

        bs = batch_size or self.batch_size
        total = len(texts)
        num_batches = (total + bs - 1) // bs

        indices = range(0, total, bs)
        if show_progress:
            indices = tqdm(
                indices,
                desc="Embedding batches",
                total=num_batches,
                unit="batch",
            )

        for start in indices:
            batch_texts = texts[start : start + bs]
            embeddings = self.embedding_model.embed_batch(batch_texts)
            yield embeddings

    def embed_all(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
        show_progress: bool = True,
    ) -> np.ndarray:
        batches = list(
            self.embed_batches(
                texts=texts,
                batch_size=batch_size,
                show_progress=show_progress,
            )
        )
        if not batches:
            return np.empty((0, self.embedding_model.dimension), dtype=np.float32)
        return np.vstack(batches)
