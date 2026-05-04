"""
llm_config.py
Centralized LLM configuration for CrewAI + Ollama + LiteLLM
"""

from crewai import LLM

def get_ollama_llm(
    model_name: str = "llama3.1",
    base_url: str = "http://localhost:11434",
    temperature: float = 0.7,
    max_tokens: int = 2048,
    timeout: int = 120
) -> LLM:
    """
    Initialize and return a CrewAI LLM configured for local Ollama
    
    Args:
        model_name: Ollama model name (default: llama3.1)
        base_url: Ollama server URL (default: localhost:11434)
        temperature: Model temperature (0.0-1.0)
        max_tokens: Maximum tokens to generate
        timeout: Request timeout in seconds
    
    Returns:
        LLM: Configured CrewAI LLM object ready for agents
    
    Example:
        llm = get_ollama_llm()
        agent = Agent(llm=llm, ...)
    """
    llm = LLM(
        model=f"ollama/{model_name}",
        base_url=base_url,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout
    )
    return llm


def verify_ollama_connection(base_url: str = "http://localhost:11434") -> bool:
    """
    Verify that Ollama is running and accessible
    
    Args:
        base_url: Ollama server URL
    
    Returns:
        bool: True if Ollama is reachable, False otherwise
    
    Example:
        if verify_ollama_connection():
            print("✅ Ollama is running")
        else:
            print("❌ Ollama is not running")
    """
    import requests
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=5)
        if response.status_code == 200:
            print("✅ Ollama is running and accessible")
            # Print available models
            models = response.json().get("models", [])
            if models:
                print(f"   Available models: {len(models)}")
                for model in models[:3]:
                    print(f"   - {model['name']}")
                if len(models) > 3:
                    print(f"   ... and {len(models) - 3} more")
            return True
        else:
            print(f"❌ Ollama returned status code: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Could not connect to Ollama at {base_url}")
        print(f"   Error: {str(e)}")
        print(f"   Make sure Ollama is running: 'ollama serve'")
        return False


# Pre-configured LLM instances for quick access
LLAMA_3_1_LLM = get_ollama_llm(model_name="llama3.1")
MISTRAL_LLM = get_ollama_llm(model_name="mistral")

if __name__ == "__main__":
    print("🔍 Testing Ollama connection...\n")
    verify_ollama_connection()