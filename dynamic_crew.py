"""
dynamic_crew.py
Factory for creating agents and tasks dynamically from user prompts
No hardcoded roles - everything is configurable at runtime
"""

from crewai import Agent, Task, Crew, LLM
from llm_config import get_ollama_llm
from typing import List, Optional


class DynamicAgentFactory:
    """
    Factory for creating agents dynamically from user-provided prompts.
    Perfect for building interactive systems where agents are created at runtime.
    
    Example:
        factory = DynamicAgentFactory()
        agent = factory.create_agent_from_prompt(
            role_description="Analyze Python code for security issues",
            expertise="Cybersecurity Expert"
        )
    """
    
    def __init__(self, llm: Optional[LLM] = None):
        """
        Initialize the factory with an LLM instance
        
        Args:
            llm: CrewAI LLM instance. If None, uses default Ollama llama3.1
        """
        self.llm = llm or get_ollama_llm()
    
    def create_agent_from_prompt(
        self, 
        role_description: str, 
        expertise: str,
        allow_delegation: bool = False,
        verbose: bool = True
    ) -> Agent:
        """
        Create an agent dynamically based on user-provided descriptions
        
        Args:
            role_description: What the agent should do (e.g., "Analyze code security")
            expertise: The agent's expertise area (e.g., "Cybersecurity Expert")
            allow_delegation: Whether agent can delegate to other agents
            verbose: Print agent reasoning to console
        
        Returns:
            Agent: A CrewAI Agent instance ready to be used
        
        Example:
            agent = factory.create_agent_from_prompt(
                role_description="Find and analyze security vulnerabilities",
                expertise="Security Researcher"
            )
        """
        agent = Agent(
            role=expertise,
            goal=role_description,
            backstory=f"You are a {expertise} with deep expertise in {role_description.lower()}. "
                      f"You provide thorough, accurate, and actionable insights.",
            llm=self.llm,
            verbose=verbose,
            allow_delegation=allow_delegation,
            max_iter=10,  # Maximum iterations to prevent infinite loops
        )
        return agent
    
    def create_task_from_prompt(
        self, 
        description: str, 
        agent: Agent,
        expected_output: Optional[str] = None,
        verbose: bool = False
    ) -> Task:
        """
        Create a task dynamically based on user input
        
        Args:
            description: What the task should accomplish
            agent: The agent assigned to execute this task
            expected_output: Description of expected output (auto-generated if None)
            verbose: Print task execution to console
        
        Returns:
            Task: A CrewAI Task instance
        
        Example:
            task = factory.create_task_from_prompt(
                description="Review this code and find vulnerabilities: ...",
                agent=security_agent,
                expected_output="List of vulnerabilities with severity levels"
            )
        """
        task = Task(
            description=description,
            agent=agent,
            expected_output=expected_output or f"Complete the following task: {description}",
            verbose=verbose,
        )
        return task
    
    def create_crew(
        self,
        agents: List[Agent],
        tasks: List[Task],
        verbose: bool = False,
        process: str = "sequential"
    ) -> Crew:
        """
        Create a crew (team) of agents with assigned tasks
        
        Args:
            agents: List of Agent instances
            tasks: List of Task instances
            verbose: Print crew execution details
            process: "sequential" (default) or "hierarchical"
        
        Returns:
            Crew: A CrewAI Crew ready to execute
        
        Example:
            crew = factory.create_crew(
                agents=[researcher_agent, writer_agent],
                tasks=[research_task, writing_task]
            )
        """
        crew = Crew(
            agents=agents,
            tasks=tasks,
            verbose=verbose,
            process=process
        )
        return crew


# Convenience function for quick single-agent task execution
def quick_task_execution(
    task_description: str,
    agent_role: str,
    agent_expertise: str,
    expected_output: Optional[str] = None,
    agent_verbose: bool = True,
    task_verbose: bool = False,
    crew_verbose: bool = False,
    verbose: Optional[bool] = None
) -> str:
    """
    Execute a single task with a dynamically created agent
    Useful for simple, one-off tasks
    
    Args:
        task_description: What you want the agent to do
        agent_role: What role the agent plays
        agent_expertise: Agent's expertise area
        expected_output: What output you expect
        verbose: Optional shorthand to set only agent verbose mode
    
    Returns:
        str: The result of the task execution
    
    Example:
        result = quick_task_execution(
            task_description="Write a Python function to calculate fibonacci",
            agent_role="Python Developer",
            agent_expertise="Expert Python Developer",
            expected_output="A well-documented Python function"
        )
        print(result)
    """
    if verbose is not None:
        agent_verbose = verbose
        task_verbose = False
        crew_verbose = False

    factory = DynamicAgentFactory()
    
    agent = factory.create_agent_from_prompt(
        role_description=agent_role,
        expertise=agent_expertise,
        verbose=agent_verbose
    )
    
    task = factory.create_task_from_prompt(
        description=task_description,
        agent=agent,
        expected_output=expected_output,
        verbose=task_verbose
    )
    
    crew = factory.create_crew(
        agents=[agent], 
        tasks=[task], 
        verbose=crew_verbose
    )
    result = crew.kickoff()
    
    return result


if __name__ == "__main__":
    print("🔧 Testing DynamicAgentFactory\n")
    
    # Example: Create a researcher agent to analyze a topic
    factory = DynamicAgentFactory()
    
    print("📝 Creating Researcher Agent...\n")
    researcher = factory.create_agent_from_prompt(
        role_description="Research and analyze latest trends in AI",
        expertise="AI Research Analyst"
    )
    
    print("📋 Creating Research Task...\n")
    research_task = factory.create_task_from_prompt(
        description="List 3 major developments in AI agents in 2026 and explain their impact",
        agent=researcher,
        expected_output="A structured summary of 3 AI agent developments"
    )
    
    print("🚀 Creating and executing crew...\n")
    crew = factory.create_crew(agents=[researcher], tasks=[research_task])
    
    print("=" * 80)
    result = crew.kickoff()
    print("=" * 80)
    
    print(f"\n✅ Task Complete!\n\nResult:\n{result}")