# Documentation Generation System with LangGraph

This project implements a multi-agent system using LangGraph to generate a high-level structure of a codebase based on the user's initial prompt and feedback.

## Features

- Processes user input to extract main topics and subtopics.
- Parses the codebase to extract code entities.
- Generates an AST and constructs a Knowledge Graph.
- Aligns user topics with code entities.
- Generates and visualizes a hierarchical structure for approval.

## Requirements

- Python 3.7+
- See `requirements.txt` for Python package dependencies.

## Setup Instructions

1. **Clone the Repository**

   ```bash
   git clone <repository_url>
   cd project_root
