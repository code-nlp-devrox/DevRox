#!/usr/bin/env python3
"""
Example script demonstrating how to use the unified LLM factory
to perform tasks with either Anthropic or OpenAI models.
"""

import argparse
from langchain_core.messages import SystemMessage, HumanMessage
from codegraph.codegraph.config import get_llm, get_model_name, get_llm_attribute

def translate_text(text, target_language="French", provider=None):
    """Translate text using the specified LLM provider"""
    
    # Get the LLM based on the specified or default provider
    llm = get_llm(provider=provider)
    
    # Create messages for translation
    messages = [
        SystemMessage(content=f"You are a helpful assistant that translates text to {target_language}."),
        HumanMessage(content=f"Translate the following text to {target_language}: {text}")
    ]
    
    # Get the response
    response = llm.invoke(messages)
    
    # Print info about which model was used
    print(f"Used {type(llm).__name__} with model: {get_model_name(llm)}")
    print(f"Temperature: {get_llm_attribute(llm, 'temperature')}")
    
    return response.content

def analyze_code(code, provider=None):
    """Analyze code using the specified LLM provider"""
    
    # Get the LLM based on the specified or default provider
    llm = get_llm(provider=provider)
    
    # Create messages for code analysis
    messages = [
        SystemMessage(content="You are a helpful code analyzer. Provide a brief analysis of the following code."),
        HumanMessage(content=f"Analyze this code:\n\n```\n{code}\n```")
    ]
    
    # Get the response
    response = llm.invoke(messages)
    
    # Print info about which model was used
    print(f"Used {type(llm).__name__} with model: {get_model_name(llm)}")
    print(f"Temperature: {get_llm_attribute(llm, 'temperature')}")
    
    return response.content

def main():
    """Main function to demonstrate the unified LLM factory"""
    
    parser = argparse.ArgumentParser(description="Demonstrate the unified LLM factory")
    parser.add_argument("--provider", choices=["anthropic", "openai"], 
                        help="The LLM provider to use (default: from environment or anthropic)")
    parser.add_argument("--task", choices=["translate", "analyze"], default="translate",
                        help="The task to perform (default: translate)")
    args = parser.parse_args()
    
    if args.task == "translate":
        text = "Hello world! I love programming in Python."
        result = translate_text(text, provider=args.provider)
        print(f"\nTranslation result:\n{result}\n")
    else:
        code = """
def factorial(n):
    if n <= 1:
        return 1
    else:
        return n * factorial(n-1)
        
# Calculate factorial of 5
result = factorial(5)
print(f"The factorial of 5 is {result}")
"""
        result = analyze_code(code, provider=args.provider)
        print(f"\nCode analysis result:\n{result}\n")

if __name__ == "__main__":
    main() 