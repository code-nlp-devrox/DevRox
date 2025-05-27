#!/usr/bin/env python3
"""
Simple script to test PRD generation with a single example.
"""

import os
import sys
from pathlib import Path

# Add the parent directory to the path so we can import codegraph modules
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from codegraph.prd_workflow.prd_generator_workflow import generate_prd
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    # Define your project here
    project_name = "Add Javascript Knowledge Graph Workflow"
    project_description = """
    Currently the JavaScript knowledge graph workflow is not generating a javascript for the schema outlined in the config.py file. Fix the workflow to generate a javascript kg with the schema outlined in the config.py file.
    """
    
    print(f"\n{'='*60}")
    print(f"Generating PRD for: {project_name}")
    print(f"{'='*60}\n")
    
    try:
        # Generate the PRD
        print("Starting PRD generation... This will take 2-5 minutes.")
        print("\nThe generator will:")
        print("1. Conduct interviews with 2 comprehensive analyst personas")
        print("2. Search the codebase for relevant patterns")
        print("3. Generate a requirements-focused PRD\n")
        
        result = generate_prd(
            project_name=project_name,
            project_description=project_description,
            provider="anthropic"  # Change to "openai" or "google" if needed
        )
        
        # Save the PRD
        output_dir = "./generated_prds"
        os.makedirs(output_dir, exist_ok=True)
        
        output_path = os.path.join(output_dir, result['filename'])
        with open(output_path, 'w') as f:
            f.write(result['prd'])
        
        print(f"\n✅ PRD generated successfully!")
        print(f"📄 File saved as: {output_path}")
        print(f"\n📋 Preview of the requirements-focused PRD:\n")
        print("="*60)
        
        # Show first 1500 characters to see the requirements format
        print(result['prd'][:1500] + "...\n[Content truncated for preview]")
        print("="*60)
        
        print(f"\n🎯 The PRD includes:")
        print("- Clear functional and non-functional requirements")
        print("- User stories with acceptance criteria")
        print("- Technical constraints and integration points")
        print("- High-level tasks without implementation details")
        print("- Risks, considerations, and open questions")
        
        print(f"\n💡 This PRD gives AI coding tools flexibility in implementation")
        print("   while being clear about requirements. It includes the")
        print("   'alwaysAttach: true' flag for automatic Cursor inclusion.")
        
    except Exception as e:
        logger.error(f"Error generating PRD: {e}")
        raise


if __name__ == "__main__":
    # Check for environment variables (optional but recommended)
    required_vars = ["NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD", "PINECONE_API_KEY"]
    missing_vars = [var for var in required_vars if not os.environ.get(var)]
    
    if missing_vars:
        print("⚠️  Warning: Missing environment variables:", ", ".join(missing_vars))
        print("The PRD generator will work but with limited codebase analysis.")
        response = input("\nContinue anyway? (y/n): ")
        if response.lower() != 'y':
            print("Exiting. Please set up the environment variables first.")
            sys.exit(1)
    
    # Check for API key
    if not os.environ.get("ANTHROPIC_API_KEY") and not os.environ.get("OPENAI_API_KEY"):
        print("❌ Error: No LLM API key found!")
        print("Please set either ANTHROPIC_API_KEY or OPENAI_API_KEY")
        sys.exit(1)
    
    main() 