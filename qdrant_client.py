from pathlib import Path
from typing import Optional

from qdrant_client import QdrantClient

from app.rag.utils.logging_utils import get_logger

logger = get_logger(__name__)


_STORAGE_DIR: str = "qdrant_storage"


class QdrantClientManager:
    _instance: Optional["QdrantClientManager"] = None
    _client: Optional[QdrantClient] = None

    def __new__(cls) -> "QdrantClientManager":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        storage_path: Optional[str] = None,
        host: Optional[str] = None,
        port: Optional[int] = None,
        api_key: Optional[str] = None,
        prefer_grpc: bool = False,
    ):
        if getattr(self, "_initialized", False):
            return
        self.storage_path = storage_path or _STORAGE_DIR
        self.host = host
        self.port = port
        self.api_key = api_key
        self.prefer_grpc = prefer_grpc
        self._initialized = True

        if self.host:
            logger.info(
                "Qdrant configured for remote: %s:%s",
                self.host,
                self.port or 6333,
            )
        else:
            storage = Path(self.storage_path)
            storage.mkdir(parents=True, exist_ok=True)
            logger.info(
                "Qdrant configured for local storage: %s",
                self.storage_path,
            )

    def get_client(self) -> QdrantClient:
        if self._client is None:
            if self.host:
                self._client = QdrantClient(
                    host=self.host,
                    port=self.port or 6333,
                    api_key=self.api_key,
                    prefer_grpc=self.prefer_grpc,
                )
            else:
                self._client = QdrantClient(path=self.storage_path)
            logger.debug("QdrantClient initialized")
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
            logger.info("QdrantClient closed")
