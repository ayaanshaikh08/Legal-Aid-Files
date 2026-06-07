import logging
from typing import List, Optional

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class EmbeddingModel:
    _instance: Optional["EmbeddingModel"] = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        if getattr(self, "_initialized", False):
            return
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model: Optional[SentenceTransformer] = None
        self._dimension: Optional[int] = None
        self._initialized = True
        logger.info(
            "EmbeddingModel configured: model=%s, device=%s",
            self.model_name,
            self.device,
        )

    def get_model(self) -> SentenceTransformer:
        if self._model is None:
            logger.info("Loading sentence transformer model: %s", self.model_name)
            self._model = SentenceTransformer(
                self.model_name,
                device=self.device,
            )
            self._dimension = self._model.get_sentence_embedding_dimension()
            logger.info(
                "Model loaded: %s, embedding dimension=%d",
                self.model_name,
                self._dimension,
            )
        return self._model

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self.get_model()
        return self._dimension

    def embed_text(self, text: str) -> np.ndarray:
        model = self.get_model()
        embedding = model.encode(
            text,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return embedding

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        if not texts:
            logger.warning("embed_batch called with empty list")
            return np.empty((0, self.dimension), dtype=np.float32)
        model = self.get_model()
        embeddings = model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return embeddings
