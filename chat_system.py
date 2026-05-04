"""
chat_system.py
Conversational interface for multi-agent systems
Enables real-time back-and-forth chatting with AI agents
"""

from crewai import Agent, Task, Crew, LLM
from llm_config import get_ollama_llm
from typing import List, Dict, Optional


class ConversationHistory:
    """Manages conversation history and context"""
    
    def __init__(self, max_messages: int = 20):
        """
        Initialize conversation history
        
        Args:
            max_messages: Maximum messages to keep (older ones are dropped)
        """
        self.messages: List[Dict[str, str]] = []
        self.max_messages = max_messages
    
    def add_message(self, role: str, content: str):
        """Add a message to history"""
        self.messages.append({
            "role": role,  # "user" or "assistant"
            "content": content
        })
        # Keep only recent messages
        if len(self.messages) > self.max_messages:
            self.messages.pop(0)
    
    def get_context(self) -> str:
        """Get formatted context from conversation history"""
        if not self.messages:
            return ""
        
        context = "Previous conversation:\n"
        for msg in self.messages[:-1]:  # Exclude last message (current query)
            role = "User" if msg["role"] == "user" else "Assistant"
            context += f"{role}: {msg['content']}\n"
        
        return context
    
    def clear(self):
        """Clear all conversation history"""
        self.messages.clear()
    
    def get_summary(self) -> str:
        """Get a summary of conversation"""
        if not self.messages:
            return "No messages yet"
        
        user_count = sum(1 for m in self.messages if m["role"] == "user")
        assistant_count = sum(1 for m in self.messages if m["role"] == "assistant")
        
        return f"({user_count} user messages, {assistant_count} assistant messages)"


class ChatableAgent:
    """Agent that can have multi-turn conversations"""
    
    def __init__(
        self,
        agent: Agent,
        llm: Optional[LLM] = None,
        verbose: bool = True
    ):
        """
        Initialize chatable agent
        
        Args:
            agent: CrewAI Agent instance
            llm: LLM instance (uses default if None)
            verbose: Show agent reasoning
        """
        self.agent = agent
        self.llm = llm or agent.llm
        self.verbose = verbose
        self.history = ConversationHistory()
    
    def chat(self, user_message: str) -> str:
        """
        Send a message and get agent response
        
        Args:
            user_message: User's message
        
        Returns:
            Agent's response
        """
        # Add user message to history
        self.history.add_message("user", user_message)
        
        # Build task with context
        context = self.history.get_context()
        if context:
            full_description = f"{context}\nUser's current question: {user_message}"
        else:
            full_description = user_message
        
        # Create task
        task = Task(
            description=full_description,
            agent=self.agent,
            expected_output="A helpful, contextual response to the user's message",
            verbose=self.verbose
        )
        
        # Create crew with single agent
        crew = Crew(
            agents=[self.agent],
            tasks=[task],
            verbose=self.verbose,
            process="sequential"
        )
        
        # Execute and get response
        response = crew.kickoff()
        
        # Add response to history
        self.history.add_message("assistant", str(response))
        
        return str(response)
    
    def chat_loop(self):
        """Interactive chat loop"""
        print("\n" + "="*80)
        print("💬 INTERACTIVE CHAT")
        print("="*80)
        print(f"\nChatting with: {self.agent.role}")
        print("Type 'exit', 'quit', or 'done' to end\n")
        print("📚 Commands: /clear (reset), /history (show), /help\n")
        
        while True:
            try:
                user_input = input("You: ").strip()
                
                if not user_input:
                    continue
                
                # Handle commands
                if user_input.startswith('/'):
                    self._handle_command(user_input)
                    continue
                
                # Check for exit
                if user_input.lower() in ['exit', 'quit', 'done', 'bye']:
                    print("\n👋 Chat ended!\n")
                    break
                
                # Chat with agent
                print("\n🤔 Thinking...\n")
                response = self.chat(user_input)
                print(f"🤖 Agent: {response}\n")
                
            except KeyboardInterrupt:
                print("\n\n⏹️  Chat interrupted.\n")
                break
            except Exception as e:
                print(f"\n❌ Error: {str(e)}\n")
    
    def _handle_command(self, command: str):
        """Handle chat commands"""
        cmd = command.lower().strip('/')
        
        if cmd in ['clear', 'reset', 'cls']:
            self.history.clear()
            print("🔄 Conversation history cleared.\n")
        
        elif cmd == 'history':
            if self.history.messages:
                print("\n📜 Conversation History:")
                for i, msg in enumerate(self.history.messages, 1):
                    role = "You" if msg["role"] == "user" else "Agent"
                    preview = msg["content"][:80] + "..." if len(msg["content"]) > 80 else msg["content"]
                    print(f"   {i}. {role}: {preview}\n")
            else:
                print("   (No messages yet)\n")
        
        elif cmd == 'help':
            print("\n📚 Chat Commands:")
            print("   /clear or /reset - Clear conversation history")
            print("   /history - Show conversation history")
            print("   /info - Show agent info")
            print("   /help - Show this help\n")
        
        elif cmd == 'info':
            print(f"\n📊 Agent Information:")
            print(f"   Role: {self.agent.role}")
            print(f"   Goal: {self.agent.goal}")
            print(f"   Messages: {self.history.get_summary()}\n")
        
        else:
            print(f"❓ Unknown command: /{cmd}\n")
    
    def get_history_summary(self) -> str:
        """Get conversation summary"""
        return self.history.get_summary()


class MultiAgentChat:
    """Chat system with multiple agents"""
    
    def __init__(self, agents: List[Agent], verbose: bool = True):
        """
        Initialize multi-agent chat
        
        Args:
            agents: List of Agent instances
            verbose: Show reasoning
        """
        self.agents = agents
        self.chatable_agents = [ChatableAgent(agent, verbose=verbose) for agent in agents]
        self.verbose = verbose
        self.primary_agent_idx = 0
    
    def switch_agent(self, agent_idx: int) -> bool:
        """Switch primary agent"""
        if 0 <= agent_idx < len(self.chatable_agents):
            self.primary_agent_idx = agent_idx
            return True
        return False
    
    def chat(self, user_message: str) -> str:
        """Send message to primary agent"""
        return self.chatable_agents[self.primary_agent_idx].chat(user_message)
    
    def chat_loop(self):
        """Interactive multi-agent chat loop"""
        print("\n" + "="*80)
        print("💬 MULTI-AGENT CHAT")
        print("="*80)
        
        print("\n🤖 Available Agents:")
        for i, agent in enumerate(self.chatable_agents):
            print(f"   {i+1}. {agent.agent.role}")
        
        print(f"\nPrimary agent: {self.chatable_agents[0].agent.role}")
        print("Type /switch to change agent")
        print("Type 'exit' to end\n")
        
        while True:
            try:
                user_input = input("You: ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() == '/switch':
                    self._switch_agent_interactive()
                    continue
                
                if user_input.startswith('/'):
                    self._handle_command(user_input)
                    continue
                
                if user_input.lower() in ['exit', 'quit', 'done']:
                    print("\n👋 Chat ended!\n")
                    break
                
                # Chat
                print("\n🤔 Thinking...\n")
                response = self.chat(user_input)
                primary = self.chatable_agents[self.primary_agent_idx].agent.role
                print(f"🤖 {primary}: {response}\n")
                
            except KeyboardInterrupt:
                print("\n\n⏹️  Chat interrupted.\n")
                break
            except Exception as e:
                print(f"\n❌ Error: {str(e)}\n")
    
    def _switch_agent_interactive(self):
        """Switch agent interactively"""
        print("\n🤖 Select Agent:")
        for i, agent in enumerate(self.chatable_agents):
            print(f"   {i+1}. {agent.agent.role}")
        
        try:
            choice = int(input("Enter agent number: ")) - 1
            if self.switch_agent(choice):
                print(f"✅ Switched to {self.chatable_agents[choice].agent.role}\n")
            else:
                print("❌ Invalid selection\n")
        except ValueError:
            print("❌ Invalid input\n")
    
    def _handle_command(self, command: str):
        """Handle commands"""
        cmd = command.lower().strip('/')
        
        if cmd == 'agents':
            print("\n🤖 Available Agents:")
            for i, agent in enumerate(self.chatable_agents):
                print(f"   {i+1}. {agent.agent.role} - {agent.agent.goal}")
            print()
        
        elif cmd == 'help':
            print("\n📚 Commands:")
            print("   /switch - Switch agent")
            print("   /agents - List all agents")
            print("   /clear - Clear history\n")
        
        else:
            print(f"❓ Unknown command: /{cmd}\n")


if __name__ == "__main__":
    print("🔧 Chat System Module\n")
    print("This module provides ChatableAgent and MultiAgentChat classes")
    print("for interactive conversations with AI agents.\n")
    print("Example usage in main.py")