# backend/test_pipeline.py
import requests
import time

BASE_URL = "http://localhost:8000/api/v1"
MOCK_MEETING_ID = "meeting_alpha_123"

# 1. Sample transcript data split into structured chunks
mock_chunks = [
    {
        "meeting_id": MOCK_MEETING_ID,
        "speaker": "Alice",
        "text": "We need to migrate our database to handle larger vector search volumes. I am thinking Qdrant because it supports hybrid search natively.",
        "timestamp_ms": 1000
    },
    {
        "meeting_id": MOCK_MEETING_ID,
        "speaker": "Bob",
        "text": "That makes sense. I can take ownership of setting up the Qdrant cluster and writing the indexing scripts this week.",
        "timestamp_ms": 15000
    },
    {
        "meeting_id": MOCK_MEETING_ID,
        "speaker": "Alice",
        "text": "Great. The major risk here is down-time during the migration. We must ensure we have a fallback strategy in case the sparse indices take too long to rebuild.",
        "timestamp_ms": 32000
    }
]

def run_validation():
    print("🚀 Starting End-to-End Backend Verification...\n")
    
    # Step A: Check API Health
    try:
        health = requests.get(f"http://localhost:8000/health")
        print(f"[*] Backend Status: {health.json()['status']}")
    except Exception:
        print("❌ Error: FastAPI server is not running. Start it with: uvicorn app.main:app --reload")
        return

    # Step B: Ingest Mock Data Chunks
    print("\n[*] Step 1: Simulating Audio Ingestion Layer...")
    for chunk in mock_chunks:
        res = requests.post(f"{BASE_URL}/ingest", json=chunk)
        if res.status_code == 200:
            print(f" ✅ Ingested chunk from {chunk['speaker']} | Point ID: {res.json()['point_id']}")
        else:
            print(f" ❌ Failed to ingest chunk: {res.text}")
            return
            
    # Give Qdrant a brief second to commit the segment updates
    time.sleep(1)

    # Step C: Test Hybrid Retrieval API
    print("\n[*] Step 2: Testing Hybrid RRF Search Tool...")
    search_payload = {
        "query": "What database are we using and what are the risks?",
        "meeting_id": MOCK_MEETING_ID,
        "limit": 2
    }
    search_res = requests.post(f"{BASE_URL}/retrieve", json=search_payload)
    print(f" ✅ Retrieved {len(search_res.json()['results'])} relevant chunks from Qdrant.")

    # Step D: Trigger LangGraph Multi-Agent Orchestration
    print("\n[*] Step 3: Triggering LangGraph Agent Pipeline (Summarizer -> Task -> Risk)...")
    analyze_payload = {"meeting_id": MOCK_MEETING_ID}
    analyze_res = requests.post(f"{BASE_URL}/analyze", json=analyze_payload)
    
    if analyze_res.status_code == 200:
        data = analyze_res.json()
        print("\n=== AGENT INTELLIGENCE OUTPUT ===")
        print(f"\n[SUMMARY]:\n{data['summary']}")
        print(f"\n[ACTION ITEMS]:\n" + "\n".join(data['action_items']))
        print(f"\n[IDENTIFIED RISKS]:\n" + "\n".join(data['risks']))
        print("=================================")
    else:
        print(f" ❌ Agent pipeline failed: {analyze_res.text}")

if __name__ == "__main__":
    run_validation()