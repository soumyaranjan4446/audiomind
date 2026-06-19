from pydantic import BaseModel, Field
from typing import Optional, List

class MeetingChunk(BaseModel):
    meeting_id: str = Field(..., description="Unique identifier for the session")
    speaker: str = Field(..., description="Name or identifier of the speaker")
    text: str = Field(..., description="The spoken text chunk")
    timestamp_ms: int = Field(..., description="Start time of the chunk in milliseconds")

class AnalyzeRequest(BaseModel):
    meeting_id: str = Field(..., description="The meeting ID to run agents against")

class QueryRequest(BaseModel):
    query: str = Field(..., description="The user's natural language question")
    meeting_id: Optional[str] = Field(None, description="Filter search to a specific meeting")
    time_sort: Optional[str] = Field(None, description="Sort results: 'asc' or 'desc'")
    limit: int = Field(5, description="Number of context chunks to return")