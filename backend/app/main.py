from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uuid

from app.models.schemas import MeetingChunk, QueryRequest, AnalyzeRequest
from app.core.database import init_db, client
from app.config import COLLECTION_NAME
from app.core.embedding import embedder
from app.core.retriever import search_meeting_memory
from app.agents.graph import agent_app
from qdrant_client import models

app = FastAPI(title="MeetingMind Core Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
def on_startup():
    init_db()

@app.get("/health")
def health_check():
    return {"status": "operational"}

@app.post("/api/v1/ingest")
def ingest_meeting_chunk(chunk: MeetingChunk):
    try:
        dense_vec, sparse_indices, sparse_values = embedder.encode(chunk.text)
        point_id = str(uuid.uuid4())
        
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=[
                models.PointStruct(
                    id=point_id,
                    vector={
                        "dense": dense_vec,
                        "sparse": models.SparseVector(indices=sparse_indices, values=sparse_values)
                    },
                    payload=chunk.model_dump()
                )
            ]
        )
        return {"status": "success", "point_id": point_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/retrieve")
def retrieve_meeting_memory(req: QueryRequest):
    try:
        results = search_meeting_memory(
            query=req.query,
            meeting_id=req.meeting_id,
            time_sort=req.time_sort,
            limit=req.limit
        )
        return {"results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/analyze")
def analyze_meeting(req: AnalyzeRequest):
    try:
        initial_state = {
            "meeting_id": req.meeting_id,
            "raw_context": "",
            "summary": "",
            "action_items": [],
            "risks": []
        }
        
        final_state = agent_app.invoke(initial_state)
        
        return {
            "meeting_id": final_state["meeting_id"],
            "summary": final_state["summary"],
            "action_items": final_state["action_items"],
            "risks": final_state["risks"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))