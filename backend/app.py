# backend/app.py
import os
import sys
import time
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.agents.graph import agent_app
from langchain_core.messages import HumanMessage

st.set_page_config(page_title="MeetingMind", page_icon="🧠", layout="wide")

if "active_meeting" not in st.session_state:
    st.session_state.active_meeting = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "known_meetings" not in st.session_state:
    st.session_state.known_meetings = ["lex_fridman_ep1", "my_youtube_test_1"] # Hardcoded your successful tests

with st.sidebar:
    st.title("🧠 MeetingMind")
    st.divider()
    
    st.header("Select Memory")
    selected = st.selectbox("Active Database", ["None"] + st.session_state.known_meetings)
    
    if selected != "None" and selected != st.session_state.active_meeting:
        st.session_state.active_meeting = selected
        st.session_state.chat_history = []
        st.rerun()

if st.session_state.active_meeting is None:
    st.info("👈 Select a meeting from the sidebar to start chatting.")
else:
    st.header(f"Swarm Chat: `{st.session_state.active_meeting}`")
    
    # Display Chat
    for msg in st.session_state.chat_history:
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        with st.chat_message(role):
            st.write(msg.content)
            
    # Input
    if prompt := st.chat_input("Ask the swarm..."):
        user_msg = HumanMessage(content=prompt)
        st.session_state.chat_history.append(user_msg)
        with st.chat_message("user"):
            st.write(prompt)
            
        input_state = {
            "messages": [user_msg],
            "meeting_id": st.session_state.active_meeting
        }
        config = {"configurable": {"thread_id": f"chat_{st.session_state.active_meeting}_{int(time.time())}"}}
        
        with st.chat_message("assistant"):
            status = st.empty()
            status.info("Orchestrating swarm...")
            try:
                for event in agent_app.stream(input_state, config):
                    for node in event.keys():
                        status.info(f"Running Agent: {node}")
                        time.sleep(0.2)
                
                final_state = agent_app.get_state(config).values
                response = final_state["messages"][-1]
                st.session_state.chat_history.append(response)
                status.empty()
                st.write(response.content)
            except Exception as e:
                status.error(f"Error: {e}")