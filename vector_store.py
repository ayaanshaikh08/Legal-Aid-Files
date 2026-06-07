from typing import Any, Dict, List, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchValue,
    PointIdsList,
    PointStruct,
    Range,
    SearchResult,
)

from app.db.collections import CollectionManager
from app.db.qdrant_client import QdrantClientManager
from app.db.schema import COLLECTION_NAME
from app.rag.utils.logging_utils import get_logger
from app.rag.utils.batching import split_into_batches

logger = get_logger(__name__)

_DEFAULT_BATCH_SIZE: int = 64


class VectorStore:

    def __init__(
        self,
        client_manager: QdrantClientManager,
        collection_name: str = COLLECTION_NAME,
    ):
        self._client_manager = client_manager
        self._client: QdrantClient = client_manager.get_client()
        self._collection_name = collection_name
        self._collection_manager = CollectionManager(client_manager)

    def _ensure_collection(self) -> None:
        if not self._collection_manager.collection_exists(self._collection_name):
            self._collection_manager.create_collection(self._collection_name)
            from app.db.payload_indexes import create_payload_indexes
            create_payload_indexes(self._client_manager, self._collection_name)

    def upsert_vector(self, record: Dict[str, Any]) -> None:
        self._ensure_collection()

        point = PointStruct(
            id=record["id"],
            vector=record["vector"],
            payload=record.get("payload", {}),
        )
        self._client.upsert(
            collection_name=self._collection_name,
            points=[point],
        )
        logger.debug("Upserted vector: id=%s", record["id"])

    def upsert_vectors(self, records: List[Dict[str, Any]]) -> None:
        if not records:
            logger.warning("upsert_vectors called with empty list")
            return

        self._ensure_collection()

        points = [
            PointStruct(
                id=r["id"],
                vector=r["vector"],
                payload=r.get("payload", {}),
            )
            for r in records
        ]
        self._client.upsert(
            collection_name=self._collection_name,
            points=points,
        )
        logger.info("Upserted %d vectors", len(points))

    def batch_upsert(
        self,
        records: List[Dict[str, Any]],
        batch_size: int = _DEFAULT_BATCH_SIZE,
    ) -> None:
        if not records:
            logger.warning("batch_upsert called with empty list")
            return

        self._ensure_collection()

        total = 0
        for batch in split_into_batches(records, batch_size):
            points = [
                PointStruct(
                    id=r["id"],
                    vector=r["vector"],
                    payload=r.get("payload", {}),
                )
                for r in batch
            ]
            self._client.upsert(
                collection_name=self._collection_name,
                points=points,
            )
            total += len(points)
            logger.debug("Batch upserted %d vectors", len(points))

        logger.info("Batch upsert complete: %d total vectors", total)

    def delete_vector(self, vector_id: str) -> None:
        if not self._collection_manager.collection_exists(self._collection_name):
            logger.warning("Collection '%s' does not exist", self._collection_name)
            return

        self._client.delete(
            collection_name=self._collection_name,
            points_selector=PointIdsList(points=[vector_id]),
        )
        logger.debug("Deleted vector: id=%s", vector_id)

    def delete_vectors(self, vector_ids: List[str]) -> None:
        if not vector_ids:
            logger.warning("delete_vectors called with empty list")
            return

        if not self._collection_manager.collection_exists(self._collection_name):
            logger.warning("Collection '%s' does not exist", self._collection_name)
            return

        self._client.delete(
            collection_name=self._collection_name,
            points_selector=PointIdsList(points=vector_ids),
        )
        logger.info("Deleted %d vectors", len(vector_ids))

    def count_vectors(self) -> int:
        if not self._collection_manager.collection_exists(self._collection_name):
            return 0

        result = self._client.count(
            collection_name=self._collection_name,
            exact=True,
        )
        return result.count

    def get_vector(
        self, vector_id: str
    ) -> Optional[Dict[str, Any]]:
        if not self._collection_manager.collection_exists(self._collection_name):
            return None

        points, _ = self._client.scroll(
            collection_name=self._collection_name,
            limit=1,
            offset=None,
            with_payload=True,
            with_vectors=True,
        )
        for point in points:
            if str(point.id) == str(vector_id):
                return {
                    "id": str(point.id),
                    "vector": point.vector,
                    "payload": point.payload or {},
                }
        return None

    def search(
        self,
        vector: List[float],
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        if not self._collection_manager.collection_exists(self._collection_name):
            logger.warning("Collection '%s' does not exist", self._collection_name)
            return []

        results: List[SearchResult] = self._client.search(
            collection_name=self._collection_name,
            query_vector=vector,
            limit=top_k,
            with_payload=True,
        )
        return [
            {
                "id": str(r.id),
                "score": r.score,
                "payload": r.payload or {},
            }
            for r in results
        ]

    def filtered_search(
        self,
        vector: List[float],
        filters: Dict[str, Any],
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        if not self._collection_manager.collection_exists(self._collection_name):
            logger.warning("Collection '%s' does not exist", self._collection_name)
            return []

        qdrant_filter = self._build_filter(filters)

        results: List[SearchResult] = self._client.search(
            collection_name=self._collection_name,
            query_vector=vector,
            query_filter=qdrant_filter,
            limit=top_k,
            with_payload=True,
        )
        return [
            {
                "id": str(r.id),
                "score": r.score,
                "payload": r.payload or {},
            }
            for r in results
        ]

    def _build_filter(self, filters: Dict[str, Any]) -> Filter:
        conditions: List[FieldCondition] = []
        for key, value in filters.items():
            if isinstance(value, dict):
                if "gte" in value or "lte" in value:
                    conditions.append(
                        FieldCondition(
                            key=key,
                            range=Range(
                                gte=value.get("gte"),
                                lte=value.get("lte"),
                            ),
                        )
                    )
                elif "gt" in value or "lt" in value:
                    conditions.append(
                        FieldCondition(
                            key=key,
                            range=Range(
                                gt=value.get("gt"),
                                lt=value.get("lt"),
                            ),
                        )
                    )
            else:
                conditions.append(
                    FieldCondition(
                        key=key,
                        match=MatchValue(value=value),
                    )
                )
        return Filter(must=conditions)
