#!/usr/bin/env python3
"""
Test script to demonstrate using the unified LLM factory.
This shows how to switch between Anthropic Claude and OpenAI models.
"""

import os
from codegraph.codegraph.config import get_llm, get_model_name, get_llm_attribute

def test_unified_llm_factory():
    """Demonstrate the unified LLM factory with different providers"""
    
    print("Testing the unified LLM factory with different providers\n")
    
    # Test with default provider (based on environment variable)
    default_llm = get_llm()
    provider_name = "OpenAI" if os.getenv("DEFAULT_LLM_PROVIDER", "").lower() == "openai" else "Anthropic"
    print(f"Default provider ({provider_name}):")
    print(f"- Type: {type(default_llm).__name__}")
    print(f"- Model: {get_model_name(default_llm)}")
    print()
    
    # Test with explicit Anthropic provider
    claude_llm = get_llm(provider="anthropic")
    print("Anthropic provider:")
    print(f"- Type: {type(claude_llm).__name__}")
    print(f"- Model: {get_model_name(claude_llm)}")
    print()
    
    # Test with explicit OpenAI provider
    openai_llm = get_llm(provider="openai")
    print("OpenAI provider:")
    print(f"- Type: {type(openai_llm).__name__}")
    print(f"- Model: {get_model_name(openai_llm)}")
    print()
    
    # Test with custom model parameters
    custom_llm = get_llm(
        model_name="gpt-4.1-mini",
        temperature=0.7,
        max_tokens=1000,
        provider="openai"
    )
    print("Custom OpenAI configuration:")
    print(f"- Type: {type(custom_llm).__name__}")
    print(f"- Model: {get_model_name(custom_llm)}")
    print(f"- Temperature: {get_llm_attribute(custom_llm, 'temperature')}")
    print()
    
    # Test with provider-specific parameters
    specific_llm = get_llm(
        provider="openai",
        model_name="gpt-4.1",
        max_retries=5,
        timeout=60
    )
    print("OpenAI with provider-specific parameters:")
    print(f"- Type: {type(specific_llm).__name__}")
    print(f"- Model: {get_model_name(specific_llm)}")
    # Use safe attribute access for parameters that might not be directly accessible
    print(f"- Max retries: {get_llm_attribute(specific_llm, 'max_retries', '(configured but not directly accessible)')}")
    print(f"- Timeout: {get_llm_attribute(specific_llm, 'timeout', '(configured but not directly accessible)')}")
    print()

if __name__ == "__main__":
    test_unified_llm_factory() 