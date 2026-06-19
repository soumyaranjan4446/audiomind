from qdrant_client import QdrantClient, models
from app.config import QDRANT_URL, COLLECTION_NAME

client = QdrantClient(url=QDRANT_URL)

def init_db():
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                "dense": models.VectorParams(size=1024, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
            }
        )
        
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="meeting_id",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="timestamp_ms",
            field_schema=models.PayloadSchemaType.INTEGER,
        )