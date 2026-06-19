# backend/chat.py
import os
import sys

# Ensure the backend directory is in the Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.agents.graph import agent_app
from langchain_core.messages import HumanMessage

def main():
    print("==================================================")
    print("🧠 MeetingMind Swarm Terminal")
    print("==================================================")
    
    # Ask for the meeting ID you just processed
    meeting_id = input("Enter Meeting ID (e.g., obama): ").strip()
    
    # Thread ID keeps the memory of the conversation alive
    config = {"configurable": {"thread_id": f"terminal_{meeting_id}"}}
    
    print(f"\n[ Connected to database for: {meeting_id} ]")
    print("Type 'exit' or 'quit' to close.\n")
    
    while True:
        user_input = input("👤 You: ")
        if user_input.lower() in ['quit', 'exit']:
            print("Shutting down swarm...")
            break
            
        input_state = {
            "messages": [HumanMessage(content=user_input)],
            "meeting_id": meeting_id
        }
        
        print("\n   [Swarm Orchestrating...]")
        
        try:
            # Stream the graph execution so you can see the agents handing off
            for event in agent_app.stream(input_state, config):
                for node_name, node_state in event.items():
                    if node_name == "supervisor":
                        print(f"   🔀 Supervisor routing to -> {node_state.get('next_action', 'unknown')}")
                    else:
                        print(f"   ⚙️  Agent Active: {node_name}")
                        
            # Fetch the final answer
            final_state = agent_app.get_state(config).values
            response = final_state["messages"][-1].content
            
            print(f"\n🤖 AI: {response}\n")
            
        except Exception as e:
            print(f"\n❌ Swarm Error: {e}\n")

if __name__ == "__main__":
    main()