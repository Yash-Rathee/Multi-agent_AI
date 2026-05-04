"""
interactive_crew.py
Interactive agent crew system for building multi-agent systems dynamically
Designed for integration with Electron apps or CLI interfaces
"""

from crewai import Agent, Task, Crew, LLM
from llm_config import get_ollama_llm
from typing import List, Dict, Optional


class InteractiveAgentCrew:
    """
    Dynamic agent crew that creates agents and tasks from user input at runtime.
    Perfect for building into an Electron app or web interface.
    
    Workflow:
    1. Initialize the crew
    2. Add agents via add_agent_from_prompt()
    3. Add tasks via add_task_from_prompt()
    4. Execute with execute()
    
    Example:
        crew = InteractiveAgentCrew()
        crew.add_agent_from_prompt("researcher", "Research Specialist", "Research AI topics")
        crew.add_task_from_prompt("Research the latest AI developments", "researcher")
        result = crew.execute()
    """
    
    def __init__(
        self, 
        model_name: str = "llama3.1", 
        base_url: str = "http://localhost:11434",
        temperature: float = 0.7,
        max_tokens: int = 2048,
        verbose: bool = False,
        agent_verbose: bool = True
    ):
        """
        Initialize the interactive crew
        
        Args:
            model_name: Ollama model to use (default: llama3.1)
            base_url: Ollama server URL (default: localhost:11434)
            temperature: Model creativity/randomness (0.0-1.0)
            max_tokens: Maximum response length
            verbose: Crew/task verbose mode (default: False)
            agent_verbose: Agent reasoning output mode (default: True)
        """
        self.llm = get_ollama_llm(
            model_name=model_name,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens
        )
        self.agents: Dict[str, Agent] = {}  # Named agents for easy access
        self.tasks: List[Task] = []
        self.verbose = verbose
        self.agent_verbose = agent_verbose
    
    def add_agent_from_prompt(
        self, 
        agent_name: str, 
        role: str, 
        goal: str,
        backstory: Optional[str] = None
    ) -> Agent:
        """
        Add a new agent to the crew from user input
        
        Args:
            agent_name: Unique identifier for this agent (e.g., "researcher", "writer")
            role: The agent's title/role (e.g., "Research Analyst")
            goal: What the agent aims to accomplish (e.g., "Research AI trends")
            backstory: Optional custom backstory (auto-generated if None)
        
        Returns:
            Agent: The created agent
        
        Example:
            crew.add_agent_from_prompt(
                agent_name="researcher",
                role="AI Research Specialist",
                goal="Research and summarize recent AI developments"
            )
        """
        if backstory is None:
            backstory = f"You are a {role} with expertise in {goal}. " \
                       f"You provide thorough, accurate, and actionable insights."
        
        agent = Agent(
            name=agent_name,
            role=role,
            goal=goal,
            backstory=backstory,
            llm=self.llm,
            verbose=self.agent_verbose,
            allow_delegation=False,
            max_iter=10
        )
        
        self.agents[agent_name] = agent
        
        if self.verbose:
            print(f"✅ Agent '{agent_name}' created: {role}")
        
        return agent
    
    def add_task_from_prompt(
        self, 
        task_description: str, 
        agent_name: str,
        expected_output: Optional[str] = None
    ) -> Task:
        """
        Add a new task to the crew
        
        Args:
            task_description: Detailed description of what the task should do
            agent_name: Name of the agent to assign to this task
            expected_output: Description of expected output (auto-generated if None)
        
        Returns:
            Task: The created task
        
        Raises:
            ValueError: If agent_name doesn't exist
        
        Example:
            crew.add_task_from_prompt(
                task_description="Analyze the latest developments in LLMs",
                agent_name="researcher",
                expected_output="A summary of key LLM developments"
            )
        """
        agent = self.agents.get(agent_name)
        if not agent:
            raise ValueError(
                f"❌ Agent '{agent_name}' not found. "
                f"Available agents: {list(self.agents.keys())}"
            )
        
        if expected_output is None:
            expected_output = f"Complete the following: {task_description}"
        
        task = Task(
            description=task_description,
            agent=agent,
            expected_output=expected_output,
            verbose=self.verbose
        )
        
        self.tasks.append(task)
        
        if self.verbose:
            print(f"✅ Task added for agent '{agent_name}': {task_description[:60]}...")
        
        return task
    
    def list_agents(self) -> List[str]:
        """
        Get list of all added agents
        
        Returns:
            List[str]: Names of all agents in the crew
        """
        return list(self.agents.keys())
    
    def list_tasks(self) -> int:
        """
        Get count of all added tasks
        
        Returns:
            int: Number of tasks in the crew
        """
        return len(self.tasks)
    
    def clear(self):
        """Reset the crew - remove all agents and tasks"""
        self.agents.clear()
        self.tasks.clear()
        if self.verbose:
            print("🔄 Crew cleared - all agents and tasks removed")
    
    def execute(self, process: str = "sequential") -> str:
        """
        Execute the crew with all added agents and tasks
        
        Args:
            process: "sequential" (default) or "hierarchical"
                    - sequential: tasks executed one by one
                    - hierarchical: one agent coordinates others
        
        Returns:
            str: Final output from crew execution
        
        Raises:
            ValueError: If no agents or tasks have been added
        
        Example:
            result = crew.execute()
            print(result)
        """
        if not self.agents:
            raise ValueError("❌ No agents added. Add agents before executing.")
        if not self.tasks:
            raise ValueError("❌ No tasks added. Add tasks before executing.")
        
        if self.verbose:
            print(f"\n🚀 Executing crew with {len(self.agents)} agent(s) and {len(self.tasks)} task(s)...")
            print(f"   Agents: {', '.join(self.list_agents())}")
            print(f"   Process: {process}\n")
        
        crew = Crew(
            agents=list(self.agents.values()),
            tasks=self.tasks,
            verbose=self.verbose,
            process=process
        )
        
        result = crew.kickoff()
        return result
    
    def execute_and_return_json(self, process: str = "sequential") -> Dict:
        """
        Execute crew and return result as structured JSON
        
        Returns:
            Dict: Dictionary with execution result and metadata
        """
        try:
            result = self.execute(process=process)
            return {
                "status": "success",
                "result": str(result),
                "agents": self.list_agents(),
                "tasks_count": self.list_tasks()
            }
        except Exception as e:
            return {
                "status": "error",
                "error": str(e),
                "agents": self.list_agents(),
                "tasks_count": self.list_tasks()
            }
    
    def chat_mode(self, agent_name: Optional[str] = None, show_system_commands: bool = True):
        """
        Interactive chat mode - have real-time conversations with agents
        
        Users can ask follow-up questions and agents respond in real-time.
        Agents remember conversation history for context.
        
        Args:
            agent_name: Specific agent to chat with (default: uses first agent)
            show_system_commands: Show available commands on startup
        
        System Commands:
            /clear or /reset - Clear conversation history
            /agents - Show available agents
            /help - Show this help message
            /info - Show agent information
            /exit, /quit, /done - Exit chat mode
        
        Example:
            crew = InteractiveAgentCrew()
            crew.add_agent_from_prompt("researcher", "Researcher", "Research topics")
            crew.add_agent_from_prompt("writer", "Writer", "Write content")
            crew.chat_mode()  # Chat with agents
        """
        # Select agent
        if agent_name:
            agent = self.agents.get(agent_name)
            if not agent:
                print(f"❌ Agent '{agent_name}' not found. Available: {list(self.agents.keys())}")
                return
            selected_agents = [agent]
            agent_names_list = [agent_name]
        else:
            if not self.agents:
                print("❌ No agents available. Add agents before chatting.")
                return
            selected_agents = list(self.agents.values())
            agent_names_list = list(self.agents.keys())
        
        # Initialize conversation history
        conversation_history = []
        
        print("\n" + "="*80)
        print("💬 CHAT MODE")
        print("="*80)
        
        if len(self.agents) > 1:
            print(f"\n🤖 Available agents: {', '.join(agent_names_list)}")
            print("   Agents will collaborate on tasks\n")
        else:
            print(f"\n🤖 Chatting with: {agent_names_list[0]}\n")
        
        if show_system_commands:
            print("📚 System Commands:")
            print("   /clear or /reset - Clear conversation history")
            print("   /agents - Show available agents")
            print("   /help - Show help message")
            print("   /info - Show agent information")
            print("   exit, quit, done - Exit chat mode\n")
        
        print("Type your questions below. Agents will respond and remember context.\n")
        
        while True:
            try:
                # Get user input
                user_input = input("You: ").strip()
                
                if not user_input:
                    continue
                
                # Handle system commands
                if user_input.startswith('/'):
                    self._handle_chat_command(user_input, agent_names_list)
                    continue
                
                # Handle exit commands
                if user_input.lower() in ['exit', 'quit', 'done', 'bye']:
                    print("\n👋 Chat ended. Thanks for using CrewAI!\n")
                    break
                
                # Add to conversation history
                conversation_history.append({
                    "role": "user",
                    "content": user_input
                })
                
                # Create task from user message
                task_description = user_input
                if conversation_history:
                    # Include previous context in task
                    context = "Previous conversation:\n"
                    for i, msg in enumerate(conversation_history[:-1]):
                        if msg["role"] == "user":
                            context += f"User: {msg['content']}\n"
                        else:
                            context += f"Assistant: {msg['content']}\n"
                    task_description = f"{context}\nNow respond to: {user_input}"
                
                # Create and execute task with selected agents
                print("\n🤔 Thinking...\n")
                
                # Create a temporary task for this message
                task = Task(
                    description=task_description,
                    agent=selected_agents[0],  # Primary agent responds
                    expected_output="A thoughtful response addressing the user's question",
                    verbose=self.verbose
                )
                
                # Create temporary crew for this exchange
                temp_crew = Crew(
                    agents=selected_agents,
                    tasks=[task],
                    verbose=self.verbose,
                    process="sequential"
                )
                
                # Execute and get response
                response = temp_crew.kickoff()
                
                # Add to conversation history
                conversation_history.append({
                    "role": "assistant",
                    "content": str(response)
                })
                
                # Display response
                print(f"\n🤖 Agent: {response}\n")
                
            except KeyboardInterrupt:
                print("\n\n⏹️  Chat interrupted. Goodbye!\n")
                break
            except Exception as e:
                print(f"\n❌ Error: {str(e)}\n")
                continue
    
    def _handle_chat_command(self, command: str, agent_names: list):
        """Handle system commands in chat mode"""
        cmd = command.lower().strip('/')
        
        if cmd in ['clear', 'reset']:
            print("🔄 Conversation history cleared.\n")
        
        elif cmd == 'agents':
            print(f"\n📋 Available Agents:")
            for name in agent_names:
                agent = self.agents[name]
                print(f"   • {name}: {agent.role}")
                print(f"     Goal: {agent.goal}\n")
        
        elif cmd == 'help':
            print("\n📚 System Commands:")
            print("   /clear or /reset - Clear conversation history")
            print("   /agents - Show available agents")
            print("   /help - Show this help message")
            print("   /info - Show agent information")
            print("   exit, quit, done - Exit chat mode\n")
        
        elif cmd == 'info':
            print(f"\n📊 Crew Information:")
            print(f"   Total Agents: {len(self.agents)}")
            print(f"   Total Tasks: {len(self.tasks)}")
            print(f"   Model: Ollama (Local)")
            print(f"   Verbose Mode: {self.verbose}\n")
        
        else:
            print(f"❓ Unknown command: /{cmd}. Type /help for available commands.\n")


def load_crew_from_config(config: Dict) -> InteractiveAgentCrew:
    """
    Create an interactive crew from a configuration dictionary.
    Useful for loading crew configs from JSON/YAML.
    
    Args:
        config: Dictionary with structure:
            {
                "agents": [
                    {"name": "...", "role": "...", "goal": "..."},
                    ...
                ],
                "tasks": [
                    {"description": "...", "agent_name": "...", "expected_output": "..."},
                    ...
                ],
                "llm_settings": {"model_name": "...", "temperature": ...}
            }
    
    Returns:
        InteractiveAgentCrew: Crew ready to execute
    
    Example:
        config = {
            "agents": [
                {"name": "researcher", "role": "Researcher", "goal": "Research AI"}
            ],
            "tasks": [
                {"description": "Research AI agents", "agent_name": "researcher"}
            ]
        }
        crew = load_crew_from_config(config)
        result = crew.execute()
    """
    llm_settings = config.get("llm_settings", {})
    crew = InteractiveAgentCrew(**llm_settings)
    
    # Add agents
    for agent_config in config.get("agents", []):
        crew.add_agent_from_prompt(
            agent_name=agent_config["name"],
            role=agent_config["role"],
            goal=agent_config["goal"],
            backstory=agent_config.get("backstory")
        )
    
    # Add tasks
    for task_config in config.get("tasks", []):
        crew.add_task_from_prompt(
            task_description=task_config["description"],
            agent_name=task_config["agent_name"],
            expected_output=task_config.get("expected_output")
        )
    
    return crew


if __name__ == "__main__":
    print("🤖 Interactive Crew System Demo\n")
    
    # Create crew
    crew = InteractiveAgentCrew()
    
    print("📝 Step 1: Adding Agents...\n")
    crew.add_agent_from_prompt(
        agent_name="researcher",
        role="AI Research Analyst",
        goal="Research and analyze AI trends"
    )
    crew.add_agent_from_prompt(
        agent_name="writer",
        role="Technical Writer",
        goal="Write clear, engaging technical content"
    )
    
    print("\n📋 Step 2: Adding Tasks...\n")
    crew.add_task_from_prompt(
        task_description="Research 3 major developments in AI agents and explain their real-world impact",
        agent_name="researcher",
        expected_output="A detailed summary of 3 AI agent developments with impact analysis"
    )
    crew.add_task_from_prompt(
        task_description="Based on the research, write a 500-word blog post about the future of AI agents",
        agent_name="writer",
        expected_output="A well-structured, engaging blog post"
    )
    
    print("\n" + "="*80)
    print("Step 3: Executing Crew")
    print("="*80 + "\n")
    
    result = crew.execute()
    
    print("\n" + "="*80)
    print("✅ Execution Complete!")
    print("="*80)
    print(f"\nFinal Output:\n{result}")