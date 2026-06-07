from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import PayloadSchemaType

from app.db.qdrant_client import QdrantClientManager
from app.db.schema import COLLECTION_NAME, INDEXED_FIELDS
from app.rag.utils.logging_utils import get_logger

logger = get_logger(__name__)

_FIELD_TYPE_MAP = {
    "keyword": PayloadSchemaType.KEYWORD,
    "integer": PayloadSchemaType.INTEGER,
    "float": PayloadSchemaType.FLOAT,
    "geo": PayloadSchemaType.GEO,
    "text": PayloadSchemaType.TEXT,
}


def create_payload_indexes(
    client_manager: QdrantClientManager,
    collection_name: str = COLLECTION_NAME,
    fields: list[str] = INDEXED_FIELDS,
) -> None:
    client: QdrantClient = client_manager.get_client()

    for field_name in fields:
        try:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_type=_FIELD_TYPE_MAP.get("keyword", PayloadSchemaType.KEYWORD),
            )
            logger.debug(
                "Payload index created on '%s'.%s",
                collection_name,
                field_name,
            )
        except UnexpectedResponse as e:
            if "already exists" in str(e).lower():
                logger.debug(
                    "Payload index already exists on '%s'.%s",
                    collection_name,
                    field_name,
                )
            else:
                logger.warning(
                    "Failed to create index on '%s'.%s: %s",
                    collection_name,
                    field_name,
                    e,
                )
