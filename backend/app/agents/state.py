from typing import TypedDict, List

class MeetingState(TypedDict):
    meeting_id: str
    raw_context: str
    summary: str
    action_items: List[str]
    risks: List[str]