import json
from typing import List, Dict, Any
import re

def count_tokens(text: str) -> int:
    """Naively approximate token count by splitting on whitespace."""
    return len(text.split())


def simple_topic_organizer(topics_list):
    """
    A completely standalone function that organizes topics and subtopics.
    Takes a flat list of topics and returns a hierarchical structure.
    No regex or complex pattern matching is used.
    """
    main_topics = []
    sub_topics_by_prefix = {}

    # First step: separate main topics from sub-topics
    for topic in topics_list:
        topic_name = topic.get("topic", "")
        words = topic_name.split()

        # Check if it starts with a number
        if words and words[0] and words[0][0].isdigit():
            # This is a sub-topic
            try:
                prefix_num = int(words[0])
                # Get the name without the number prefix
                name_parts = words[1:]
                if name_parts:
                    actual_name = " ".join(name_parts)
                else:
                    actual_name = topic_name

                if prefix_num not in sub_topics_by_prefix:
                    sub_topics_by_prefix[prefix_num] = []

                sub_topics_by_prefix[prefix_num].append({
                    "name": actual_name,
                    "summary": topic.get("summary", ""),
                    "files": topic.get("files", []),
                    "mentioned_in_batches": topic.get("mentioned_in_batches", [])
                })
            except (ValueError, IndexError):
                main_topics.append({
                    "topic": topic_name,
                    "summary": topic.get("summary", ""),
                    "files": topic.get("files", []),
                    "mentioned_in_batches": topic.get("mentioned_in_batches", []),
                    "sub_topics": []
                })
        else:
            main_topics.append({
                "topic": topic_name,
                "summary": topic.get("summary", ""),
                "files": topic.get("files", []),
                "mentioned_in_batches": topic.get("mentioned_in_batches", []),
                "sub_topics": []
            })

    # Second step: assign sub-topics to main topics based on ordering
    for i, main_topic in enumerate(main_topics):
        prefix_to_check = i + 1
        if prefix_to_check in sub_topics_by_prefix:
            for sub in sub_topics_by_prefix[prefix_to_check]:
                main_topic["sub_topics"].append({
                    "sub_topic": sub["name"],
                    "summary": sub["summary"],
                    "files": sub["files"],
                    "mentioned_in_batches": sub.get("mentioned_in_batches", [])
                })
            del sub_topics_by_prefix[prefix_to_check]

    # Third step: create main topics for any orphaned sub-topics
    for prefix, subs in sub_topics_by_prefix.items():
        if subs:
            all_files = []
            all_batches = []
            for sub in subs:
                all_files.extend(sub.get("files", []))
                all_batches.extend(sub.get("mentioned_in_batches", []))

            unique_files = list(dict.fromkeys(all_files))
            unique_batches = list(dict.fromkeys(all_batches))

            new_main = {
                "topic": f"Component Group {prefix}",
                "summary": f"Collection of related components",
                "files": unique_files,
                "mentioned_in_batches": unique_batches,
                "sub_topics": []
            }

            for sub in subs:
                new_main["sub_topics"].append({
                    "sub_topic": sub["name"],
                    "summary": sub["summary"],
                    "files": sub["files"],
                    "mentioned_in_batches": sub.get("mentioned_in_batches", [])
                })

            main_topics.append(new_main)

    return main_topics


def parse_final_summary(text: str) -> Dict[str, Any]:
    """
    Parses the final aggregated summary text into a nested JSON structure
    under the key "codebase_documentation".
    
    Enhanced version that handles more varied document structures and robustly
    extracts topics and subtopics from technical documentation.
    """
    # Normalize line endings and clean up text
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    
    # Find the overall summary - everything before the component descriptions
    component_section_patterns = [
        re.compile(r'#+\s*(Component Descriptions|Key Projects|Main Components|Major Features|Primary Features)', re.IGNORECASE),
        re.compile(r'#+\s*([0-9]+\.\s*[A-Z])', re.IGNORECASE)  # Matches numbered components like "## 1. AI-Driven..."
    ]
    
    # Find where component descriptions begin
    component_match_pos = len(text)
    for pattern in component_section_patterns:
        matches = list(pattern.finditer(text))
        if matches:
            pos = matches[0].start()
            if pos < component_match_pos:
                component_match_pos = pos
    
    # Split into overall summary and the rest
    overall_summary = text[:component_match_pos].strip() if component_match_pos < len(text) else text
    remaining_text = text[component_match_pos:] if component_match_pos < len(text) else ""
    
    # Extract component interactions section
    component_interactions = ""
    interactions_patterns = [
        re.compile(r'#+\s*(Component Interactions and Integration Points|Integration Points|Component Integration|How Components Work Together)', re.IGNORECASE)
    ]
    
    for pattern in interactions_patterns:
        interactions_match = pattern.search(text)
        if interactions_match:
            interactions_start = interactions_match.start()
            interactions_section = text[interactions_start:]
            
            # Find the next header to determine where this section ends
            next_header = re.search(r'#+\s+[A-Za-z]', interactions_section[10:])
            if next_header:
                interactions_end = next_header.start() + 10
                component_interactions = interactions_section[:interactions_end].strip()
            else:
                # If no next header, take up to questions section or end
                questions_match = re.search(r'#+\s+Questions', interactions_section)
                if questions_match:
                    interactions_end = questions_match.start()
                    component_interactions = interactions_section[:interactions_end].strip()
                else:
                    component_interactions = interactions_section.strip()
            
            # Remove the heading itself
            heading_end = interactions_section.find('\n')
            if heading_end > 0:
                component_interactions = component_interactions[heading_end:].strip()
            
            break
    
    # Extract Questions Needing Clarification section to prevent it being mistaken for component topics
    questions_section = ""
    questions_pattern = re.compile(r'#+\s*(Questions Needing Clarification|Questions for Clarification)', re.IGNORECASE)
    questions_match = questions_pattern.search(text)
    
    if questions_match:
        questions_start = questions_match.start()
        questions_section_text = text[questions_start:]
        
        # Find the next section header after questions
        next_section = re.search(r'#+\s+[A-Za-z]', questions_section_text[10:])
        if next_section:
            questions_end = next_section.start() + 10
            questions_section = questions_section_text[:questions_end].strip()
        else:
            questions_section = questions_section_text.strip()
    
    # Extract component connections/topic connections
    topic_connections = []
    connections_pattern = re.compile(r'#+\s*(Component Relationships|Topic Connections|Integration Points)', re.IGNORECASE)
    connections_match = connections_pattern.search(remaining_text)
    
    if connections_match:
        connections_section = remaining_text[connections_match.start():]
        # Find the next section header after connections
        next_section = re.search(r'#+\s*[A-Za-z]', connections_section[10:])
        if next_section:
            connections_section = connections_section[:next_section.start() + 10]
        
        # Extract bullet points or lines from connections section
        for line in connections_section.split('\n'):
            line = line.strip()
            if line.startswith('-') or line.startswith('*'):
                connection_text = line[1:].strip()
                if connection_text and not connection_text.isspace():
                    topic_connections.append(connection_text)
    
    # Extract topics and subtopics
    topics = []
    current_topic = None
    
    # Pattern to identify main topics (level 2 or 3 headings, or numbered items)
    main_topic_pattern = re.compile(r'^(?:#+\s*(?:[0-9]+\.)?\s*([^#\n]+)|(?:[0-9]+)\.\s*([^:\n]+)(?:\s*[:–—-]|$))', re.MULTILINE)
    
    # Find all potential main topics in the text - exclude the Questions Needing Clarification section
    remaining_text_without_questions = remaining_text
    if questions_section and questions_section in remaining_text:
        remaining_text_without_questions = remaining_text.replace(questions_section, "")
    
    main_topic_matches = list(main_topic_pattern.finditer(remaining_text_without_questions))
    
    for i, match in enumerate(main_topic_matches):
        # Determine the bounds of this section (to next heading or end)
        section_start = match.start()
        section_end = len(remaining_text_without_questions)
        if i < len(main_topic_matches) - 1:
            section_end = main_topic_matches[i+1].start()
        
        section_text = remaining_text_without_questions[section_start:section_end]
        
        # Extract the topic name
        topic_name = match.group(1) if match.group(1) else match.group(2)
        topic_name = topic_name.strip()
        
        # Clean up the topic name (remove "Topic:" prefix if present)
        if "Topic:" in topic_name:
            topic_name = topic_name.split("Topic:", 1)[1].strip()
            
        # Skip sections that are clearly not component descriptions
        if any(excluded in topic_name.lower() for excluded in ["question", "conclusion", "introduction", "overview", "architecture", "component interactions"]):
            continue
        
        # Also skip any numbered items that are likely questions or examples
        if re.match(r'^[0-9]+\.\s+', topic_name) and ('?' in topic_name or topic_name.startswith('**')):
            continue
            
        # Extract summary - look for the first paragraph after the heading
        summary_match = re.search(r'(?:\n|^)([^\n#]+)(?:\n|$)', section_text)
        topic_summary = summary_match.group(1).strip() if summary_match else ""
        
        # Extract files if mentioned
        topic_files = []
        files_match = re.search(r'Files:\s*([^\n]+)(?:\n|$)', section_text)
        if files_match:
            files_text = files_match.group(1).strip()
            topic_files = [f.strip() for f in re.split(r',|\n', files_text) if f.strip()]
        
        # Create the topic entry
        current_topic = {
            "topic": topic_name,
            "summary": topic_summary,
            "files": topic_files,
            "sub_topics": []
        }
        
        # Find subtopics in this section
        subtopic_pattern = re.compile(r'(?:^[0-9]+\.[0-9]+\.\s*([^\n]+)|^####\s*([^\n]+)|^\s*(?:[-*])\s*(?:Sub-Topic:)?\s*([^\n]+))', re.MULTILINE)
        subtopic_matches = list(subtopic_pattern.finditer(section_text))
        
        for subtopic_match in subtopic_matches:
            # Get the subtopic name from whichever group matched
            subtopic_name = next((g for g in subtopic_match.groups() if g), "").strip()
            
            # Clean up subtopic name
            if "Sub-Topic:" in subtopic_name:
                subtopic_name = subtopic_name.split("Sub-Topic:", 1)[1].strip()
            
            # Remove any asterisks or other markers that might cause formatting issues
            subtopic_name = re.sub(r'^\*+', '', subtopic_name).strip()
            
            # Skip if this is likely not a real subtopic
            if len(subtopic_name) < 3 or "file" in subtopic_name.lower():
                continue
            
            # Extract subtopic summary - text after the name until next line break
            subtopic_summary = ""
            if ":" in subtopic_name:
                parts = subtopic_name.split(":", 1)
                subtopic_name = parts[0].strip()
                subtopic_summary = parts[1].strip()
            
            # Extract files for this subtopic if mentioned
            subtopic_files = []
            subtopic_pos = subtopic_match.start()
            subtopic_end = section_end
            next_subtopic = next((sm for sm in subtopic_matches if sm.start() > subtopic_pos), None)
            if next_subtopic:
                subtopic_end = next_subtopic.start()
            
            subtopic_section = section_text[subtopic_pos:subtopic_end]
            sub_files_match = re.search(r'Files:\s*([^\n]+)(?:\n|$)', subtopic_section)
            if sub_files_match:
                files_text = sub_files_match.group(1).strip()
                subtopic_files = [f.strip() for f in re.split(r',|\n', files_text) if f.strip()]
            
            # Add the subtopic
            current_topic["sub_topics"].append({
                "sub_topic": subtopic_name,
                "summary": subtopic_summary,
                "files": subtopic_files
            })
        
        # Add the topic to our list
        topics.append(current_topic)
    
    # If we couldn't extract topics using headings, try to use lists or other structure
    if not topics:
        # Look for numbered lists
        list_items = re.finditer(r'(?:^|\n)([0-9]+)\.\s+([^\n]+)', text)
        for item in list_items:
            topic_name = item.group(2).strip()
            if ":" in topic_name:
                name_parts = topic_name.split(":", 1)
                topic_name = name_parts[0].strip()
                topic_summary = name_parts[1].strip()
            else:
                topic_summary = ""
            
            topics.append({
                "topic": topic_name,
                "summary": topic_summary,
                "files": [],
                "sub_topics": []
            })
    
    # Extract clarification questions from the questions section
    clarification_questions = []
    if questions_section:
        # Find all questions marked with numbers or bullets
        for line in questions_section.split('\n'):
            line = line.strip()
            # Look for numbered or bulleted lines with question marks
            if (re.match(r'^[0-9]+\.', line) or line.startswith('-') or line.startswith('*')) and '?' in line:
                clarification_questions.append(line.strip())
    
    # Final result structure
    return {
        "codebase_documentation": {
            "overall_summary": overall_summary,
            "topics": topics,
            "topic_connections": topic_connections,
            "component_interactions": component_interactions,
            "clarification_questions": clarification_questions[:5]  # Limit to 5 questions
        }
    }


def convert_summary_to_markdown(
    final_summary_text: str,
    metadata: Dict[str, Any] = None,
    unanswered_questions: List[Dict[str, str]] = None
) -> str:
    """
    Converts the final summary text into a well-formatted Markdown document.
    """
    markdown = []
    overall_summary = ""
    projects_text = ""
    connections_text = ""

    key_projects_idx = final_summary_text.find("Key Projects in the Codebase:")
    if key_projects_idx > 0:
        overall_summary = final_summary_text[:key_projects_idx].strip()
        temp_text = final_summary_text[key_projects_idx:]
        topic_connections_idx = temp_text.find("Topic Connections:")
        if topic_connections_idx > 0:
            projects_text = temp_text[:topic_connections_idx].replace("Key Projects in the Codebase:", "").strip()
            connections_text = temp_text[topic_connections_idx:].replace("Topic Connections:", "").strip()
        else:
            projects_text = temp_text.replace("Key Projects in the Codebase:", "").strip()
    else:
        overall_summary = final_summary_text

    # Title
    markdown.append("# Codebase Documentation Summary\n")

    # Metadata
    if metadata:
        markdown.append("## Metadata\n")
        if "repository" in metadata:
            repo = metadata["repository"]
            markdown.append(f"**Repository:** {repo.get('name', 'Unknown')}\n")
            markdown.append(f"**Language:** {repo.get('language', 'Unknown')}\n")
            markdown.append(f"**Total Files:** {repo.get('file_count', 0)}\n")

        if "generated_at" in metadata:
            markdown.append(f"**Generated At:** {metadata['generated_at']}\n")

        if "analyzed_modules_count" in metadata:
            markdown.append(f"**Analyzed Modules:** {metadata['analyzed_modules_count']}\n")

        markdown.append("\n")

    # Overall summary
    if overall_summary:
        markdown.append("## Overall Summary\n")
        markdown.append(overall_summary + "\n\n")

    # Key projects
    if projects_text:
        markdown.append("## Key Projects in the Codebase\n")
        for line in projects_text.split('\n'):
            line = line.strip()
            if not line:
                continue
            if line and line[0].isdigit() and '. ' in line[:10]:
                topic_line = line[line.find('. ') + 2:]
                markdown.append(f"### {topic_line}\n")
            elif line and line[0].isdigit() and '.' in line[:5] and line[line.find('.') + 1].isdigit():
                subtopic_line = line[line.find(' ') + 1:]
                markdown.append(f"#### {subtopic_line}\n")
            else:
                markdown.append(line + "\n")
        markdown.append("\n")

    # Topic connections
    if connections_text:
        markdown.append("## Topic Connections\n")
        for line in connections_text.split('\n'):
            line = line.strip()
            if not line:
                continue
            if line.startswith('-') or line.startswith('*'):
                markdown.append(line + "\n")
            else:
                markdown.append("- " + line + "\n")

    # Unanswered questions
    if unanswered_questions:
        markdown.append("\n## Open Questions\n")
        markdown.append(
            "The following questions about the codebase could not be fully answered. "
            "They might need further investigation:\n\n"
        )
        for i, q in enumerate(unanswered_questions, 1):
            markdown.append(f"### Question {i}\n")
            markdown.append(f"**Question:** {q.get('question', 'Unknown')}\n")
            if 'context' in q:
                markdown.append(f"**Context:** {q.get('context', '')}\n")
            markdown.append("\n")

    return "\n".join(markdown)
