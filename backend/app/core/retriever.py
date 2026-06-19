from qdrant_client import models
from app.core.database import client
from app.config import COLLECTION_NAME
from app.core.embedding import embedder

def search_meeting_memory(query: str, meeting_id: str = None, time_sort: str = None, limit: int = 5):
    dense_vec, sparse_indices, sparse_values = embedder.encode(query)
    
    query_filter = None
    if meeting_id:
        query_filter = models.Filter(
            must=[models.FieldCondition(key="meeting_id", match=models.MatchValue(value=meeting_id))]
        )

    sparse_query = models.SparseVector(indices=sparse_indices, values=sparse_values)
    
    response = client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            models.Prefetch(query=dense_vec, using="dense", limit=limit * 2, filter=query_filter),
            models.Prefetch(query=sparse_query, using="sparse", limit=limit * 2, filter=query_filter),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=limit
    )
    
    results = [
        {
            "score": point.score,
            "text": point.payload["text"],
            "speaker": point.payload["speaker"],
            "meeting_id": point.payload["meeting_id"],
            "timestamp_ms": point.payload["timestamp_ms"]
        }
        for point in response.points
    ]

    if time_sort == "asc":
        results = sorted(results, key=lambda x: x["timestamp_ms"])
    elif time_sort == "desc":
        results = sorted(results, key=lambda x: x["timestamp_ms"], reverse=True)
        
    return results