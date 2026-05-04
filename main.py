"""
main.py
Complete standalone examples for using the dynamic CrewAI + Ollama system
with real-time chat capabilities
Run with: python3 main.py
"""

import sys
from llm_config import verify_ollama_connection, get_ollama_llm
from dynamic_crew import DynamicAgentFactory, quick_task_execution
from interactive_crew import InteractiveAgentCrew, load_crew_from_config
from chat_system import ChatableAgent, MultiAgentChat


def ask_for_chat() -> bool:
    """Ask user if they want to chat with agents"""
    print("\n" + "-"*80)
    response = input("💬 Do you want to chat with the agent(s)? (y/n): ").strip().lower()
    return response == 'y'


def example_1_single_agent_task():
    """
    Example 1: Simple single-agent task with optional chat
    Perfect for quick, one-off tasks
    """
    print("\n" + "="*80)
    print("EXAMPLE 1: Single Agent, Single Task (Quick Execution)")
    print("="*80 + "\n")
    
    print("📝 Task: Write a Python function to check if a number is prime\n")
    
    result = quick_task_execution(
        task_description="Write a well-commented Python function that checks if a number is prime. Include example usage.",
        agent_role="Python Developer",
        agent_expertise="Expert Python Developer",
        expected_output="A complete, tested Python function with documentation",
        verbose=True
    )
    
    # Offer chat
    if ask_for_chat():
        factory = DynamicAgentFactory()
        agent = factory.create_agent_from_prompt(
            role_description="Continue helping with Python development",
            expertise="Expert Python Developer"
        )
        chatable = ChatableAgent(agent)
        chatable.chat_loop()
    
    return result


def example_2_multi_agent_research():
    """
    Example 2: Multi-agent system with research and analysis + chat
    Researcher gathers info, analyzer provides insights
    """
    print("\n" + "="*80)
    print("EXAMPLE 2: Multi-Agent System (Research + Analysis)")
    print("="*80 + "\n")
    
    factory = DynamicAgentFactory()
    
    print("🔧 Setting up agents...\n")
    
    # Create researcher agent
    researcher = factory.create_agent_from_prompt(
        role_description="Research and analyze information on topics",
        expertise="Information Research Specialist",
        verbose=True
    )
    
    # Create analyzer agent
    analyzer = factory.create_agent_from_prompt(
        role_description="Analyze and provide insights on researched information",
        expertise="Data Analysis Expert",
        verbose=True
    )
    
    print("\n📋 Creating tasks...\n")
    
    # Research task
    research_task = factory.create_task_from_prompt(
        description="Research the top 3 AI frameworks used by enterprises in 2026 (LangChain, CrewAI, AutoGen). "
                   "Include their key features and use cases.",
        agent=researcher,
        expected_output="A detailed summary of 3 AI frameworks with their features",
        verbose=False
    )
    
    # Analysis task
    analysis_task = factory.create_task_from_prompt(
        description="Based on the research, analyze which framework would be best for different use cases: "
                   "1) Quick prototyping 2) Production systems 3) Complex multi-agent workflows",
        agent=analyzer,
        expected_output="Detailed analysis with recommendations for each use case",
        verbose=False
    )
    
    print("🚀 Executing crew...\n")
    
    crew = factory.create_crew(
        agents=[researcher, analyzer],
        tasks=[research_task, analysis_task],
        verbose=False
    )
    
    result = crew.kickoff()
    
    # Offer multi-agent chat
    if ask_for_chat():
        print("\n💬 Starting multi-agent chat...\n")
        multi_chat = MultiAgentChat([researcher, analyzer])
        multi_chat.chat_loop()
    
    return result


def example_3_interactive_system():
    """
    Example 3: Interactive system - create agents from user prompts + chat
    """
    print("\n" + "="*80)
    print("EXAMPLE 3: Interactive Agent System")
    print("="*80 + "\n")
    
    crew = InteractiveAgentCrew(verbose=False, agent_verbose=True)
    
    print("📝 Creating agents dynamically...\n")
    
    # Add first agent
    crew.add_agent_from_prompt(
        agent_name="code_reviewer",
        role="Senior Code Reviewer",
        goal="Review code and identify improvements"
    )
    
    # Add second agent
    crew.add_agent_from_prompt(
        agent_name="documenter",
        role="Technical Documentation Expert",
        goal="Write clear technical documentation"
    )
    
    print("\n📋 Creating tasks dynamically...\n")
    
    # Add first task
    crew.add_task_from_prompt(
        task_description="Review this Python code for quality, performance, and security:\n\n"
                        "def process_data(items):\n"
                        "    result = []\n"
                        "    for item in items:\n"
                        "        if item > 0:\n"
                        "            result.append(item * 2)\n"
                        "    return result",
        agent_name="code_reviewer",
        expected_output="Code review with specific improvements suggested"
    )
    
    # Add second task
    crew.add_task_from_prompt(
        task_description="Based on the code review, write comprehensive documentation for the improved code",
        agent_name="documenter",
        expected_output="Complete technical documentation with usage examples"
    )
    
    print("\n🚀 Executing crew...\n")
    
    result = crew.execute()
    
    # Offer chat with crew
    if ask_for_chat():
        print("\n💬 Starting crew chat...\n")
        crew.chat_mode()
    
    return result


def example_4_config_based_crew():
    """
    Example 4: Load crew from configuration + chat
    """
    print("\n" + "="*80)
    print("EXAMPLE 4: Configuration-Based Crew")
    print("="*80 + "\n")
    
    config = {
        "llm_settings": {
            "model_name": "llama3.1",
            "temperature": 0.7
        },
        "agents": [
            {
                "name": "project_manager",
                "role": "Project Manager",
                "goal": "Plan and organize AI projects"
            },
            {
                "name": "developer",
                "role": "AI Developer",
                "goal": "Implement AI solutions"
            }
        ],
        "tasks": [
            {
                "description": "Create a project plan for building a local AI chatbot using CrewAI and Ollama. "
                              "Include timeline, milestones, and resources needed.",
                "agent_name": "project_manager",
                "expected_output": "A detailed project plan with timeline and milestones"
            },
            {
                "description": "Based on the project plan, outline the development steps and technologies needed",
                "agent_name": "developer",
                "expected_output": "A technical implementation plan"
            }
        ]
    }
    
    print("⚙️  Loading crew from configuration...\n")
    
    crew = load_crew_from_config(config)
    
    print(f"✅ Crew loaded with {len(crew.list_agents())} agents and {crew.list_tasks()} tasks\n")
    print("🚀 Executing crew...\n")
    
    result = crew.execute()
    
    # Offer chat
    if ask_for_chat():
        print("\n💬 Starting crew chat...\n")
        crew.chat_mode()
    
    return result


def example_5_interactive_prompt():
    """
    Example 5: Interactive prompt system
    """
    print("\n" + "="*80)
    print("EXAMPLE 5: Interactive Prompt System")
    print("="*80 + "\n")
    
    # Simulate user inputs
    user_inputs = [
        {
            "agent_name": "ml_expert",
            "role": "Machine Learning Expert",
            "goal": "Explain ML concepts clearly"
        }
    ]
    
    tasks_inputs = [
        {
            "description": "Explain how transformer models work in AI. Use simple analogies to make it understandable.",
            "agent_name": "ml_expert",
            "expected_output": "Clear explanation of transformers with analogies and examples"
        }
    ]
    
    crew = InteractiveAgentCrew(verbose=False, agent_verbose=True)
    
    print("👤 User-Provided Agents:\n")
    for agent_input in user_inputs:
        crew.add_agent_from_prompt(
            agent_name=agent_input["agent_name"],
            role=agent_input["role"],
            goal=agent_input["goal"]
        )
    
    print("\n📝 User-Provided Tasks:\n")
    for task_input in tasks_inputs:
        crew.add_task_from_prompt(
            task_description=task_input["description"],
            agent_name=task_input["agent_name"],
            expected_output=task_input["expected_output"]
        )
    
    print("\n🚀 Executing crew...\n")
    
    result = crew.execute()
    
    # Offer chat
    if ask_for_chat():
        print("\n💬 Starting crew chat...\n")
        crew.chat_mode()
    
    return result


def example_7_free_chat_mode():
    """
    Example 7: Free Chat Mode (NEW)
    User creates custom agents and chats with them in real-time
    """
    print("\n" + "="*80)
    print("EXAMPLE 7: FREE CHAT MODE")
    print("="*80 + "\n")
    
    crew = InteractiveAgentCrew(verbose=False, agent_verbose=True)
    
    print("🤖 CREATE YOUR CUSTOM AGENT(S)\n")
    
    num_agents = input("How many agents do you want to create? (1-5): ").strip()
    
    try:
        num_agents = int(num_agents)
        if not 1 <= num_agents <= 5:
            print("❌ Please enter a number between 1 and 5")
            return
    except ValueError:
        print("❌ Invalid input")
        return
    
    # Create agents
    for i in range(num_agents):
        print(f"\n📝 Agent {i+1}:")
        agent_name = input("  Name (e.g., 'researcher'): ").strip()
        agent_role = input("  Role (e.g., 'Research Specialist'): ").strip()
        agent_goal = input("  Goal (e.g., 'Research AI topics'): ").strip()
        
        if not agent_name or not agent_role or not agent_goal:
            print("❌ All fields are required")
            continue
        
        crew.add_agent_from_prompt(
            agent_name=agent_name,
            role=agent_role,
            goal=agent_goal
        )
    
    print(f"\n✅ Created {len(crew.list_agents())} agent(s): {', '.join(crew.list_agents())}\n")
    
    # Start chat
    crew.chat_mode()


def run_all_examples():
    """Run all 5 examples in sequence"""
    print("\n🚀 Running all examples...\n")
    
    examples = [
        ("Example 1", example_1_single_agent_task),
        ("Example 2", example_2_multi_agent_research),
        ("Example 3", example_3_interactive_system),
        ("Example 4", example_4_config_based_crew),
        ("Example 5", example_5_interactive_prompt),
    ]
    
    for name, example_func in examples:
        try:
            example_func()
            print(f"\n✅ {name} completed")
            
            # Ask if user wants to continue
            response = input("\nContinue to next example? (y/n): ").strip().lower()
            if response != 'y':
                break
        
        except Exception as e:
            print(f"\n❌ {name} failed: {str(e)}")
            continue
    
    print("\n" + "="*80)
    print("✅ ALL EXAMPLES COMPLETED!")
    print("="*80)


def main_menu():
    """
    Interactive menu to choose which example to run
    """
    print("\n" + "="*80)
    print("🤖 DYNAMIC CREWAI + OLLAMA SYSTEM")
    print("="*80)
    
    # Verify Ollama connection first
    print("\n🔍 Checking Ollama connection...\n")
    if not verify_ollama_connection():
        print("\n❌ Please start Ollama first: ollama serve")
        sys.exit(1)
    
    examples = {
        "1": ("Single Agent Task (Quick)", example_1_single_agent_task),
        "2": ("Multi-Agent Research System", example_2_multi_agent_research),
        "3": ("Interactive Agent System", example_3_interactive_system),
        "4": ("Configuration-Based Crew", example_4_config_based_crew),
        "5": ("Interactive Prompt System", example_5_interactive_prompt),
        "7": ("Free Chat Mode ⭐", example_7_free_chat_mode),
        "6": ("Run All Examples", None),
        "0": ("Exit", None),
    }
    
    while True:
        print("\n" + "="*80)
        print("📋 AVAILABLE OPTIONS:\n")
        for key in ["1", "2", "3", "4", "5", "7"]:
            if key in examples:
                title, _ = examples[key]
                print(f"   {key}) {title}")
        print(f"   6) Run All Examples")
        print(f"   0) Exit\n")
        
        choice = input("Select an option (0-7): ").strip()
        
        if choice == "0":
            print("\n👋 Goodbye!\n")
            sys.exit(0)
        
        elif choice == "6":
            run_all_examples()
            response = input("\nRun another example? (y/n): ").strip().lower()
            if response != 'y':
                print("\n👋 Goodbye!\n")
                break
        
        elif choice in examples:
            title, func = examples[choice]
            if func:
                try:
                    func()
                    response = input("\nRun another example? (y/n): ").strip().lower()
                    if response != 'y':
                        print("\n👋 Goodbye!\n")
                        break
                except Exception as e:
                    print(f"\n❌ Error: {str(e)}")
                    continue
        
        else:
            print("\n❌ Invalid choice. Please select 0-7")


def run_simple_example():
    """
    Run the simplest example without menu (useful for testing)
    """
    print("\n🤖 Simple CrewAI + Ollama Example\n")
    
    print("✅ Verifying Ollama connection...\n")
    if not verify_ollama_connection():
        print("\n❌ Ollama is not running!")
        print("Please start Ollama in another terminal: ollama serve")
        sys.exit(1)
    
    print("\n" + "="*80)
    print("Creating a simple agent to write Python code")
    print("="*80 + "\n")
    
    factory = DynamicAgentFactory()
    
    agent = factory.create_agent_from_prompt(
        role_description="Write clean, efficient Python code",
        expertise="Python Expert"
    )
    
    task = factory.create_task_from_prompt(
        description="Write a Python function that returns the sum of all odd numbers in a list",
        agent=agent
    )
    
    crew = factory.create_crew(agents=[agent], tasks=[task])
    result = crew.kickoff()
    
    print("\n" + "="*80)
    print("✅ Result:")
    print("="*80 + "\n")
    # print(result)
    
    # Offer chat
    if ask_for_chat():
        chatable = ChatableAgent(agent)
        chatable.chat_loop()


if __name__ == "__main__":
    # Uncomment the version you want to run:
    
    # Option 1: Interactive menu (choose which example) - RECOMMENDED
    main_menu()
    
    # Option 2: Run simple example (no menu)
    # run_simple_example()