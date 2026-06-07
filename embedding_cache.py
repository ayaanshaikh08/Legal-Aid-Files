import hashlib
import json
import logging
import sqlite3
import threading
import time
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingCache:

    def __init__(self, db_path: str = "embedding_cache.db"):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    text_hash TEXT PRIMARY KEY,
                    embedding TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.commit()
            conn.close()
        logger.debug("Embedding cache initialized at %s", self.db_path)

    def _hash(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get(self, text: str) -> Optional[np.ndarray]:
        text_hash = self._hash(text)
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.execute(
                "SELECT embedding FROM embeddings WHERE text_hash = ?",
                (text_hash,),
            )
            row = cursor.fetchone()
            conn.close()
        if row is not None:
            vector = np.array(json.loads(row[0]), dtype=np.float32)
            logger.debug("Cache hit: hash=%s...", text_hash[:8])
            return vector
        logger.debug("Cache miss: hash=%s...", text_hash[:8])
        return None

    def set(self, text: str, embedding: np.ndarray) -> None:
        text_hash = self._hash(text)
        embedding_json = json.dumps(embedding.tolist())
        created_at = time.time()
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.execute(
                """
                INSERT OR REPLACE INTO embeddings (text_hash, embedding, created_at)
                VALUES (?, ?, ?)
                """,
                (text_hash, embedding_json, created_at),
            )
            conn.commit()
            conn.close()
        logger.debug("Cached: hash=%s..., dim=%d", text_hash[:8], embedding.shape[0])

    def exists(self, text: str) -> bool:
        text_hash = self._hash(text)
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.execute(
                "SELECT 1 FROM embeddings WHERE text_hash = ?",
                (text_hash,),
            )
            result = cursor.fetchone() is not None
            conn.close()
        return result

    def clear(self) -> None:
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.execute("DELETE FROM embeddings")
            conn.commit()
            conn.close()
        logger.info("Embedding cache cleared")
