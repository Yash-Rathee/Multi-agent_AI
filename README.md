# Dynamic CrewAI + Ollama Local AI System

A complete, production-ready system for building dynamic multi-agent AI systems locally using **CrewAI**, **Ollama**, and **LiteLLM** with **real-time chat capabilities**.

**Key Features:**
- ✅ 100% Local - No API keys, no cloud calls
- ✅ Zero Cost - Free inference on your laptop
- ✅ Dynamic Agents - Create agents from user prompts at runtime
- ✅ Multi-Agent Orchestration - Team-based task execution
- ✅ **Real-Time Chat** - Have conversations with agents (multi-turn) 💬
- ✅ Memory & Context - Agents remember conversation history
- ✅ System Commands - /clear, /help, /info, /agents
- ✅ Full Stack - CLI with interactive chat interface

---

## 📋 Project Structure

```
my-agentic-ai/
├── venv/                          # Python virtual environment
├── .env.example                   # Environment variables template
├── requirements.txt               # Python dependencies
├── llm_config.py                  # LLM configuration & initialization
├── dynamic_crew.py                # Dynamic agent factory
├── interactive_crew.py            # Interactive multi-agent system with chat
├── chat_system.py                 # Chat system (ChatableAgent, MultiAgentChat)
├── main.py                        # CLI with 7 menu options + chat
└── README.md                      # This file
```

---

## 🚀 Quick Start

### 1. Prerequisites

- **Ollama** installed and running
  ```bash
  # macOS/Linux
  curl -fsSL https://ollama.ai/install.sh | sh
  
  # Then start Ollama
  ollama serve
  ```

- **Python 3.10+**
- **WSL2 Ubuntu** (if on Windows)

### 2. Setup

```bash
# Create project directory
mkdir my-agentic-ai
cd my-agentic-ai

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Copy all project files, then install dependencies
pip install -r requirements.txt
```

### 3. Verify Ollama Connection

```bash
python -c "from llm_config import verify_ollama_connection; verify_ollama_connection()"
```

### 4. Run the System

```bash
python3 main.py
```

Expected output:
```
🤖 DYNAMIC CREWAI + OLLAMA SYSTEM

🔍 Checking Ollama connection...

✅ Ollama is running and accessible

📋 AVAILABLE OPTIONS:

   1) Single Agent Task (Quick)
   2) Multi-Agent Research System
   3) Interactive Agent System
   4) Configuration-Based Crew
   5) Interactive Prompt System
   7) Free Chat Mode ⭐
   6) Run All Examples
   0) Exit

Select an option (0-7):
```

---

## 💬 CHAT FEATURES (NEW!)

### **After Each Task, You Can Chat:**

```
Example 1: Single Agent Task

📝 Task: Write a Python function to check if a number is prime

[Agent responds with code...]

✅ Result: [Python function]

💬 Do you want to chat with the agent(s)? (y/n): y

💬 INTERACTIVE CHAT

Chatting with: Expert Python Developer
Type 'exit', 'quit', or 'done' to end

📚 System Commands:
   /clear or /reset - Clear conversation history
   /agents - Show available agents
   /help - Show this help message
   /info - Show agent information
   exit, quit, done - Exit chat mode

You: Can you add error handling to the function?

🤔 Thinking...

🤖 Agent: Absolutely! Here's the updated function with error handling...

You: What about performance for very large numbers?

🤖 Agent: Good question! For large numbers, you might want to consider...

You: exit

👋 Chat ended. Thanks for using CrewAI!
```

---

## 📚 Menu Options Explained

### **Option 1-5: Task-Based with Chat**

Each option runs a complete example, then offers interactive chat:

| Option | What It Does | Chat Partner |
|--------|------------|-------------|
| 1️⃣ Single Agent | Quick one-off task | 1 Agent |
| 2️⃣ Multi-Agent Research | Research + analysis | 2 Agents |
| 3️⃣ Interactive System | Custom code review | 2 Agents |
| 4️⃣ Config-Based | Project planning | 2 Agents |
| 5️⃣ Interactive Prompts | Custom setup | N Agents |

### **Option 7: Free Chat Mode** ⭐ **NEW**

Create your own agents and chat with them directly:

```bash
$ python3 main.py
Select (0-7): 7

🤖 CREATE YOUR CUSTOM AGENT(S)

How many agents do you want to create? (1-5): 2

📝 Agent 1:
  Name (e.g., 'researcher'): researcher
  Role (e.g., 'Research Analyst'): AI Expert
  Goal (e.g., 'Research topics'): Discuss AI trends

📝 Agent 2:
  Name (e.g., 'writer'): writer
  Role (e.g., 'Writer'): Technical Writer
  Goal (e.g., 'Write articles'): Explain concepts clearly

✅ Created 2 agent(s): researcher, writer

💬 CHAT MODE

🤖 Available agents: researcher, writer

Type your questions below. Agents will respond and remember context.

📚 System Commands:
   /clear or /reset - Clear conversation history
   /agents - Show available agents
   /help - Show help message
   /info - Show agent information
   exit, quit, done - Exit chat mode

You: What are the top 5 AI trends in 2026?

[Agent responds...]

You: Can you elaborate on LLMs?

[Agent continues conversation with context...]

You: /agents

📋 Available Agents:
   • researcher: AI Expert
   • writer: Technical Writer

You: exit

👋 Chat ended.
```

---

## 🎮 Chat System Commands

**In any chat mode:**

| Command | What It Does |
|---------|-------------|
| `/clear` or `/reset` | Clear conversation history |
| `/agents` | Show all available agents |
| `/help` | Show command help |
| `/info` | Show agent/crew information |
| `exit`, `quit`, `done` | End chat |

---

## 📖 How the Chat System Works

### **1. Single Agent Chat**

```python
from chat_system import ChatableAgent
from dynamic_crew import DynamicAgentFactory

factory = DynamicAgentFactory()
agent = factory.create_agent_from_prompt(
    role_description="Help with Python",
    expertise="Python Expert"
)

# Create chatable agent
chatable = ChatableAgent(agent)

# Start interactive chat loop
chatable.chat_loop()
```

### **2. Multi-Agent Chat**

```python
from chat_system import MultiAgentChat
from interactive_crew import InteractiveAgentCrew

crew = InteractiveAgentCrew()
crew.add_agent_from_prompt("researcher", "Researcher", "Research")
crew.add_agent_from_prompt("writer", "Writer", "Write")

# Start multi-agent chat
crew.chat_mode()
```

### **3. How Context Works**

- Each message is added to conversation history
- When agent responds, it includes previous context
- Maximum 20 messages kept (configurable)
- `/clear` resets the conversation
- Agents understand follow-up questions

---

## 🔧 Configuration

### Model Selection

```bash
# See available models
ollama list

# Pull a model
ollama pull mistral
ollama pull llama3.1:70b

# Change in code:
python3 main.py
# Agents automatically use your installed models
```

### Temperature & Response Style

Edit when creating agents:

```python
from llm_config import get_ollama_llm

# More creative responses
llm = get_ollama_llm(temperature=0.9)

# More deterministic
llm = get_ollama_llm(temperature=0.2)
```

---

## 📊 Files Overview

### **New File: `chat_system.py`**

Contains:
- `ConversationHistory` - Manages chat history
- `ChatableAgent` - Single agent with chat capability
- `MultiAgentChat` - Multiple agents with agent switching

**Key Methods:**
- `chat(user_message)` - Send message, get response
- `chat_loop()` - Interactive chat loop
- History tracking and context management

### **Updated: `interactive_crew.py`**

New method:
- `chat_mode(agent_name=None)` - Interactive chat with agents

Features:
- Multi-turn conversations
- Context awareness
- System commands (/clear, /help, /info, /agents)

### **Updated: `main.py`**

New structure:
- Options 1-5: Examples with optional chat
- Option 7: Free Chat Mode (create agents then chat)
- `ask_for_chat()` - Prompts after each task
- Better menu system

---

## 💡 Usage Examples

### **Example: Chat with Python Expert**

```bash
$ python3 main.py
Select (0-7): 7

How many agents: 1

Agent 1:
  Name: pythonpro
  Role: Python Expert
  Goal: Help with Python problems

💬 CHAT MODE

You: How do I optimize list comprehensions?

🤖 pythonpro: List comprehensions are already fast! However...

You: What about generator expressions?

🤖 pythonpro: Great follow-up! Generators are even more memory efficient...

You: Can you show a practical example?

🤖 pythonpro: Absolutely! Here's a real-world example...

You: exit
```

### **Example: Multi-Agent Discussion**

```bash
Select (0-7): 2

[Multi-Agent Research executes...]

✅ Result: [Analysis from researcher and analyzer]

💬 Do you want to chat with the agent(s)? (y/n): y

💬 MULTI-AGENT CHAT

Available agents: researcher, analyzer

You: Can you compare LangChain vs CrewAI more deeply?

🤔 Thinking...

🤖 Analyzer: [Detailed comparison with context from research]

You: What's the learning curve for beginners?

🤖 Analyzer: Based on our earlier analysis, LangChain has...

You: /agents

📋 Available Agents:
   • researcher: Information Research Specialist
   • analyzer: Data Analysis Expert

You: exit
```

---

## 🐛 Troubleshooting

### "Ollama is not running"
```bash
# Start Ollama in another terminal
ollama serve
```

### "Chat doesn't show agent thinking"
The chat shows agent thinking by default. If you want to change:
```python
# In chat_system.py, set verbose=False
chatable = ChatableAgent(agent, verbose=False)
```

### Chat exits immediately
- Make sure you type `y` when asked about chat
- Type `exit` explicitly to end chat
- Use complete words (not just 'e')

### Agent gives weird responses
- Clear history: `/clear`
- Try a different model: `ollama pull mistral`
- Increase temperature for creativity: `temperature=0.8`

---

## 📝 For Your Resume

**Project Title:**
"Local Multi-Agent AI System with Real-Time Chat Interface"

**Key Accomplishments:**
- Built dynamic multi-agent orchestration system using CrewAI with real-time chat
- Implemented conversation history and context management for coherent multi-turn interactions
- Resolved LangChain/CrewAI compatibility using LiteLLM routing
- Created 7 interactive menu options with seamless agent/chat switching
- Deployed 100% locally on laptop using Ollama (zero API costs)

**Technical Highlights:**
- Multi-agent orchestration with persistent conversation history
- Dynamic agent creation from user prompts (no hardcoding)
- System commands (/clear, /help, /agents, /info)
- Context-aware responses using conversation tracking
- Support for 1-N agents with switching capability

**GitHub Points:**
- Real-time chat as differentiator (most students don't have this)
- Clean UI/UX with clear agent/user separation
- Complete error handling
- 7 working examples in one menu system
- Show how to handle multi-turn conversations with LLMs

---

## 📚 Learning Resources

- [CrewAI Documentation](https://docs.crewai.com)
- [LiteLLM Documentation](https://docs.litellm.ai)
- [Ollama Documentation](https://ollama.ai)

---

## ✅ Success Checklist

After setup, verify:
- [ ] `ollama serve` runs without errors
- [ ] `python3 main.py` shows menu
- [ ] Option 1 executes successfully
- [ ] Chat works (type `/help`)
- [ ] `/clear` resets conversation
- [ ] Option 7 creates custom agents
- [ ] Can chat with multiple agents

---

## 🎁 Pro Tips

1. **Use the menu**: Each option shows different capabilities
2. **Try Option 7 first**: Easiest to understand
3. **Ask follow-ups**: Show agent context awareness
4. **Use system commands**: `/info` and `/agents` are useful
5. **Mix models**: Try Mistral (fast) vs Llama (better quality)
6. **Temperature matters**: 0.7 default, 0.9 for creative, 0.2 for precise

---

**Happy chatting! 🚀💬**