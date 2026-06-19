# backend/test_chat.py
import os
import sys

# Ensure the backend directory is in the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.agents.graph import agent_app
from langchain_core.messages import HumanMessage

def chat_interface():
    # Use the exact ID you used when you ran the YouTube worker
    MEETING_ID = "my_youtube_test_1"
    
    # Session thread ID for multi-turn memory tracking
    config = {"configurable": {"thread_id": "session_1"}}

    print("=======================================")
    print(f"🎙️ MeetingMind Multi-Agent Chat Started")
    print(f"   Target Video ID: {MEETING_ID}")
    print("   Type 'exit' or 'quit' to stop.")
    print("=======================================\n")

    while True:
        try:
            user_input = input("You: ")
            if user_input.lower() in ['quit', 'exit']:
                break
                
            print("\n--- Processing ---")
            
            initial_state = {
                "messages": [HumanMessage(content=user_input)],
                "meeting_id": MEETING_ID
            }
            
            # Stream the execution to see which agent is running
            for event in agent_app.stream(initial_state, config=config):
                for node_name, node_state in event.items():
                    # This lets us track the agent handoffs in real-time
                    if "next_action" in node_state and node_name == "supervisor":
                        print(f"🔀 [Supervisor] Routing request to -> {node_state['next_action']}\n")
                    
            # Pull the final conversational state to display the last message
            final_state = agent_app.get_state(config).values
            if "messages" in final_state and final_state["messages"]:
                print(f"AI: {final_state['messages'][-1].content}\n")
            else:
                print("AI: [No response generated]\n")
                
        except Exception as e:
            print(f"❌ Error during execution: {e}\n")

if __name__ == "__main__":
    chat_interface()