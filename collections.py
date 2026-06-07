from typing import List

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import VectorParams

from app.db.qdrant_client import QdrantClientManager
from app.db.schema import COLLECTION_NAME, DISTANCE, VECTOR_SIZE
from app.rag.utils.logging_utils import get_logger

logger = get_logger(__name__)


class CollectionManager:

    def __init__(self, client_manager: QdrantClientManager):
        self._client_manager = client_manager
        self._client: QdrantClient = client_manager.get_client()

    def collection_exists(self, collection_name: str = COLLECTION_NAME) -> bool:
        collections = self._client.get_collections().collections
        return any(c.name == collection_name for c in collections)

    def create_collection(
        self,
        collection_name: str = COLLECTION_NAME,
        vector_size: int = VECTOR_SIZE,
    ) -> bool:
        if self.collection_exists(collection_name):
            logger.info(
                "Collection '%s' already exists, skipping creation",
                collection_name,
            )
            return False

        self._client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=DISTANCE,
            ),
        )
        logger.info(
            "Collection '%s' created (size=%d, distance=%s)",
            collection_name,
            vector_size,
            DISTANCE.name,
        )
        return True

    def delete_collection(self, collection_name: str = COLLECTION_NAME) -> bool:
        if not self.collection_exists(collection_name):
            logger.warning(
                "Collection '%s' does not exist, skipping deletion",
                collection_name,
            )
            return False

        self._client.delete_collection(collection_name=collection_name)
        logger.info("Collection '%s' deleted", collection_name)
        return True

    def recreate_collection(
        self,
        collection_name: str = COLLECTION_NAME,
        vector_size: int = VECTOR_SIZE,
    ) -> bool:
        self.delete_collection(collection_name)
        self.create_collection(collection_name, vector_size)
        logger.info("Collection '%s' recreated", collection_name)
        return True

    def list_collections(self) -> List[str]:
        collections = self._client.get_collections().collections
        return [c.name for c in collections]
