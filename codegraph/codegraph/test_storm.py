"""
Script to run the STORM workflow from the command line with custom parameters.
python test_storm.py --topic "This is a project that uses AI Agentic workflows to create documentation at different levels of abstraction - file level, high level for overall codebase level summary, and topic-wise for key business logics. It creates a knowledge graph of the entire repository and has a chabot connected to it." --file-path "codegraph/chatbot/src/bot/reflection_bot.py" --output "test_report.md"
"""
# !/usr/bin/env python3
"""
Script to run the STORM Research workflow for code documentation.
This script handles running the STORMWorkflow class with custom topic and file path.
"""

import argparse
import sys
sys.path.append("/Users/arjungathwala/DevRox/DevRox")
from codegraph.codegraph.storm_workflow import STORMWorkflow


def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Run STORM workflow')
    parser.add_argument('--topic', required=True, help='Description of the codebase')
    parser.add_argument('--file-path', required=True, help='Path to the file to analyze')
    parser.add_argument('--output', default='storm_report.md', help='Output file path')
    parser.add_argument('--report-type', default='comprehensive', 
                        choices=['comprehensive', 'integration', 'both'],
                        help='Type of report to generate: comprehensive (for AI coding), integration (for documentation), or both')
    args = parser.parse_args()

    # Print confirmation
    print(f"Starting analysis of {args.file_path}")

    # Create and run the workflow
    workflow = STORMWorkflow(topic=args.topic, file_path=args.file_path)
    reports = workflow.run()

    # Get the requested report(s)
    comprehensive_report = reports.get("comprehensive_report", "")
    integration_report = reports.get("concise_report", "")

    # Save the report(s) based on the requested type
    if args.report_type == 'comprehensive' or args.report_type == 'both':
        output_path = args.output
        if args.report_type == 'both':
            # Add suffix for comprehensive report
            name, ext = output_path.rsplit('.', 1) if '.' in output_path else (output_path, '')
            output_path = f"{name}_comprehensive.{ext}" if ext else f"{name}_comprehensive"
            
        with open(output_path, 'w') as f:
            f.write(comprehensive_report)
        print(f"Comprehensive report saved to {output_path}")
        
    if args.report_type == 'integration' or args.report_type == 'both':
        output_path = args.output
        if args.report_type == 'both':
            # Add suffix for integration report
            name, ext = output_path.rsplit('.', 1) if '.' in output_path else (output_path, '')
            output_path = f"{name}_integration.{ext}" if ext else f"{name}_integration"
            
        with open(output_path, 'w') as f:
            f.write(integration_report)
        print(f"Integration report saved to {output_path}")

    print(f"Analysis complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())