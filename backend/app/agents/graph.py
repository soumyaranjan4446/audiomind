# backend/app/agents/graph.py
import os
from typing import List, Literal, Annotated
from typing_extensions import TypedDict
from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage, AnyMessage, AIMessage

from app.config import LLM_BASE_URL, LLM_API_KEY, LLM_MODEL_NAME
from app.agents.state import MeetingState
from app.core.retriever import search_meeting_memory

# Ensure environment variables are loaded
load_dotenv()

# Universal LLM connection
llm = ChatOpenAI(
    model=LLM_MODEL_NAME, 
    base_url=LLM_BASE_URL,
    api_key=LLM_API_KEY,
    temperature=0.1
)

# --- 1. EXTENDED STATE DEFINITION ---
class MultiAgentMeetingState(MeetingState, total=False):
    messages: Annotated[List[AnyMessage], add_messages]
    next_action: str
    summary: str
    action_items: List[str]
    risks: List[str]
    critique: str

# --- 2. THE ANALYTICAL PIPELINE (Core Processing + QA) ---

def retrieve_node(state: MultiAgentMeetingState) -> dict:
    """Pulls full chronological context for a specific meeting."""
    results = search_meeting_memory(query="", meeting_id=state.get("meeting_id", ""), time_sort="asc", limit=200)
    transcript = "\n".join([f"[{r['timestamp_ms']}ms] {r['speaker']}: {r['text']}" for r in results])
    return {"raw_context": transcript}

def summarizer_node(state: MultiAgentMeetingState) -> dict:
    """Generates the executive summary."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an executive assistant. Summarize the following meeting transcript clearly and concisely."),
        ("user", "{context}")
    ])
    response = (prompt | llm).invoke({"context": state.get("raw_context", "")})
    return {"summary": response.content}

def critic_node(state: MultiAgentMeetingState) -> dict:
    """Self-correction agent that verifies the generated summary against the raw transcript."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a stringent QA Critic. Review the provided summary against the transcript. Identify any hallucinations, factual inaccuracies, or missing critical points. Provide a concise critique. If the summary is perfectly accurate, output exactly: '✅ Passed Quality Assurance'."),
        ("user", "Transcript: {context}\n\nSummary: {summary}")
    ])
    response = (prompt | llm).invoke({
        "context": state.get("raw_context", ""), 
        "summary": state.get("summary", "")
    })
    return {"critique": response.content}

def task_node(state: MultiAgentMeetingState) -> dict:
    """Extracts assignees and tasks."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Extract a list of actionable tasks from the transcript. Format strictly as '- [Assignee]: [Task]'."),
        ("user", "{context}")
    ])
    response = (prompt | llm).invoke({"context": state.get("raw_context", "")})
    tasks = [task.strip() for task in response.content.split('\n') if task.strip().startswith('-')]
    return {"action_items": tasks}

def risk_node(state: MultiAgentMeetingState) -> dict:
    """Identifies blockers or unresolved issues."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Identify any technical or business risks, blockers, or unresolved questions discussed in this meeting. Format strictly as bullet points starting with '-'."),
        ("user", "{context}")
    ])
    response = (prompt | llm).invoke({"context": state.get("raw_context", "")})
    risks = [risk.strip() for risk in response.content.split('\n') if risk.strip().startswith('-')]
    return {"risks": risks}

def report_compiler_node(state: MultiAgentMeetingState) -> dict:
    """Packages the analytical results into a single conversational message for the user."""
    summary = state.get("summary", "No summary generated.")
    critique = state.get("critique", "No critique available.")
    tasks = "\n".join(state.get("action_items", ["- None found."]))
    risks = "\n".join(state.get("risks", ["- None found."]))
    
    final_report = (
        f"📊 **Executive Meeting Report**\n\n"
        f"**Summary:**\n{summary}\n\n"
        f"**QA Critic Feedback:**\n{critique}\n\n"
        f"**Action Items:**\n{tasks}\n\n"
        f"**Risks & Blockers:**\n{risks}"
    )
    # Appending to messages ensures it prints in your test_chat.py script!
    return {"messages": [AIMessage(content=final_report)]}


# --- 3. THE FUNCTIONAL SWARM AGENTS ---

def chat_agent_node(state: MultiAgentMeetingState) -> dict:
    """Handles pinpoint accuracy RAG responses using targeted semantic searches."""
    messages = state.get("messages", [])
    meeting_id = state.get("meeting_id", "")
    last_query = messages[-1].content
    
    semantic_results = search_meeting_memory(query=last_query, meeting_id=meeting_id, limit=8)
    context_snippet = "\n".join([f"[{r['timestamp_ms']}ms] {r['speaker']}: {r['text']}" for r in semantic_results])
    
    system_prompt = f"""You are a Conversational RAG Specialist. Answer the user's question directly using the retrieved meeting text below. 
    Maintain a professional, context-grounded posture. If the information is not present, indicate that.
    
    --- RETRIEVED EXCERPTS ---
    {context_snippet}
    -------------------------------"""
    
    response = llm.invoke([SystemMessage(content=system_prompt)] + messages)
    return {"messages": [response]}

def quiz_agent_node(state: MultiAgentMeetingState) -> dict:
    """Compiles custom multiple-choice quizzes for learning evaluation."""
    messages = state.get("messages", [])
    meeting_id = state.get("meeting_id", "")
    
    quiz_context = search_meeting_memory(query="key arguments concepts details", meeting_id=meeting_id, limit=12)
    context_snippet = "\n".join([f"{r['speaker']}: {r['text']}" for r in quiz_context])
    
    system_prompt = f"""You are a Quiz Master. Generate exactly 3 educational multiple-choice questions based on the transcript context.
    Include options A, B, C, and D for each. Hide the answer key neatly at the bottom.
    
    --- RECORDING MATERIAL ---
    {context_snippet}
    --------------------------"""
    
    response = llm.invoke([SystemMessage(content=system_prompt)] + messages)
    return {"messages": [response]}

def action_tracker_node(state: MultiAgentMeetingState) -> dict:
    """Synthesizes tasks across the database acting as a task aggregator."""
    messages = state.get("messages", [])
    meeting_id = state.get("meeting_id", "")
    
    results = search_meeting_memory(query="action items tasks follow-ups required next steps", meeting_id=meeting_id, limit=15)
    context_snippet = "\n".join([f"{r['speaker']}: {r['text']}" for r in results])
    
    system_prompt = f"""You are an Action Item Aggregator. Synthesize all actionable tasks found in the following retrieved context. 
    Format them as a clean checklist. If none exist, state that no clear actions were found.
    
    --- RETRIEVED TASK CONTEXT ---
    {context_snippet}
    ------------------------------"""
    
    response = llm.invoke([SystemMessage(content=system_prompt)] + messages)
    return {"messages": [response]}

def coder_agent_node(state: MultiAgentMeetingState) -> dict:
    """Extracts technical stacks, code logic, or architectural designs from tutorials."""
    messages = state.get("messages", [])
    meeting_id = state.get("meeting_id", "")
    
    results = search_meeting_memory(query="code syntax architecture database frontend backend framework algorithm", meeting_id=meeting_id, limit=12)
    context_snippet = "\n".join([f"{r['speaker']}: {r['text']}" for r in results])
    
    system_prompt = f"""You are a Senior Systems Architect. Extract and explain any technical stacks, code snippets, architectures, or algorithms discussed in the context. 
    Format your response cleanly using Markdown code blocks where appropriate.
    
    --- RETRIEVED TECHNICAL CONTEXT ---
    {context_snippet}
    -----------------------------------"""
    
    response = llm.invoke([SystemMessage(content=system_prompt)] + messages)
    return {"messages": [response]}


# --- 4. THE SUPERVISOR & ROUTING LOGIC ---

def supervisor_node(state: MultiAgentMeetingState) -> dict:
    """Analyzes user intent to delegate to the right node."""
    messages = state.get("messages", [])
    
    if not messages:
        return {"next_action": "run_analytics"}
        
    last_user_message = messages[-1].content
    
    system_prompt = """You are an AI Boardroom Supervisor orchestrating a multi-agent swarm.
    Based on the user's input, route to the single most relevant agent name.
    
    AVAILABLE AGENTS:
    - "chat_agent": User asks a general question, needs context, or wants to discuss the meeting/video.
    - "quiz_agent": User asks for a test, quiz, flashcards, or study material.
    - "action_tracker": User asks to find, list, or aggregate their action items/tasks.
    - "coder_agent": User asks about technical details, code, tech stacks, or architectures.
    - "run_analytics": User explicitly asks for a full summary, executive report, or risk analysis.
    
    Respond with ONLY the exact string value of the agent name."""
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}")
    ])
    
    response = (prompt | llm).invoke({"input": last_user_message})
    route = response.content.strip().lower()
    
    valid_routes = ["chat_agent", "quiz_agent", "action_tracker", "coder_agent", "run_analytics"]
    if route not in valid_routes:
        route = "chat_agent"
        
    return {"next_action": route}

def supervisor_router(state: MultiAgentMeetingState) -> Literal["retrieve", "chat_agent", "quiz_agent", "action_tracker", "coder_agent"]:
    action = state.get("next_action")
    if action == "run_analytics":
        return "retrieve"
    return action

# --- 5. GRAPH ASSEMBLAGE ---

workflow = StateGraph(MultiAgentMeetingState)

# Add all nodes
workflow.add_node("supervisor", supervisor_node)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("summarize", summarizer_node)
workflow.add_node("critic", critic_node)
workflow.add_node("extract_tasks", task_node)
workflow.add_node("analyze_risks", risk_node)
workflow.add_node("report_compiler", report_compiler_node)

workflow.add_node("chat_agent", chat_agent_node)
workflow.add_node("quiz_agent", quiz_agent_node)
workflow.add_node("action_tracker", action_tracker_node)
workflow.add_node("coder_agent", coder_agent_node)

# Flow Execution
workflow.add_edge(START, "supervisor")

# The fan-out from the supervisor
workflow.add_conditional_edges("supervisor", supervisor_router)

# Route A: The Sequential Analytical Engine (Retrieve -> Summarize -> Critic -> Tasks -> Risks -> Output)
workflow.add_edge("retrieve", "summarize")
workflow.add_edge("summarize", "critic")
workflow.add_edge("critic", "extract_tasks")
workflow.add_edge("extract_tasks", "analyze_risks")
workflow.add_edge("analyze_risks", "report_compiler")
workflow.add_edge("report_compiler", END)

# Route B: Functional Swarm Agents
workflow.add_edge("chat_agent", END)
workflow.add_edge("quiz_agent", END)
workflow.add_edge("action_tracker", END)
workflow.add_edge("coder_agent", END)

# Persistent Memory Checkpointer
memory_checkpointer = MemorySaver()

# Expose compiled multi-agent application
agent_app = workflow.compile(checkpointer=memory_checkpointer)