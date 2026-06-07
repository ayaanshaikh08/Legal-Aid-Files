from typing import Any, Dict

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse

from app.db.collections import CollectionManager
from app.db.qdrant_client import QdrantClientManager
from app.db.schema import COLLECTION_NAME
from app.rag.utils.logging_utils import get_logger

logger = get_logger(__name__)


def check_connection(client_manager: QdrantClientManager) -> bool:
    try:
        client: QdrantClient = client_manager.get_client()
        client.get_collections()
        return True
    except Exception as e:
        logger.error("Qdrant connection check failed: %s", e)
        return False


def collection_health(
    client_manager: QdrantClientManager,
    collection_name: str = COLLECTION_NAME,
) -> Dict[str, Any]:
    client: QdrantClient = client_manager.get_client()
    mgr = CollectionManager(client_manager)
    exists = mgr.collection_exists(collection_name)

    if not exists:
        return {
            "collection_name": collection_name,
            "exists": False,
            "status": "not_found",
            "vector_count": 0,
        }

    try:
        info = client.get_collection(collection_name=collection_name)
        return {
            "collection_name": collection_name,
            "exists": True,
            "status": info.status,
            "vector_count": info.points_count,
            "config": {
                "vector_size": info.config.params.vectors.size,
                "distance": str(info.config.params.vectors.distance),
            },
        }
    except Exception as e:
        logger.error("Collection health check failed: %s", e)
        return {
            "collection_name": collection_name,
            "exists": True,
            "status": "error",
            "error": str(e),
        }


def vector_count(
    client_manager: QdrantClientManager,
    collection_name: str = COLLECTION_NAME,
) -> int:
    from app.db.vector_store import VectorStore

    store = VectorStore(client_manager, collection_name)
    return store.count_vectors()


def storage_usage(
    client_manager: QdrantClientManager,
) -> Dict[str, Any]:
    client: QdrantClient = client_manager.get_client()

    try:
        collections = client.get_collections().collections
        total_points = 0
        collection_details = []

        for col in collections:
            info = client.get_collection(collection_name=col.name)
            count = info.points_count
            total_points += count
            collection_details.append(
                {
                    "name": col.name,
                    "vector_count": count,
                    "status": info.status,
                }
            )

        return {
            "total_collections": len(collections),
            "total_vectors": total_points,
            "collections": collection_details,
        }
    except Exception as e:
        logger.error("Storage usage check failed: %s", e)
        return {
            "error": str(e),
        }


def database_summary(
    client_manager: QdrantClientManager,
    collection_name: str = COLLECTION_NAME,
) -> Dict[str, Any]:
    connected = check_connection(client_manager)
    if not connected:
        return {
            "connected": False,
            "status": "unreachable",
        }

    health = collection_health(client_manager, collection_name)
    usage = storage_usage(client_manager)

    return {
        "connected": True,
        "status": "healthy",
        "primary_collection": health,
        "storage": usage,
    }
