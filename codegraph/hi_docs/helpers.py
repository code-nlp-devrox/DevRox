import json
from typing import List, Dict, Any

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
    """
    sections = []
    text_to_split = text

    # Find "Key Projects in the Codebase:"
    key_projects_idx = text_to_split.find("Key Projects in the Codebase:")
    if key_projects_idx > 0:
        sections.append(text_to_split[:key_projects_idx].strip())
        text_to_split = text_to_split[key_projects_idx:]
    else:
        sections.append(text_to_split)
        text_to_split = ""

    # Find "Topic Connections:"
    topic_connections_idx = text_to_split.find("Topic Connections:")
    if topic_connections_idx > 0:
        sections.append(text_to_split[:topic_connections_idx].strip())
        sections.append(text_to_split[topic_connections_idx:].strip())
    elif text_to_split:
        sections.append(text_to_split)

    overall_summary = sections[0] if sections else ""
    projects_text = ""
    topic_connections = []

    if len(sections) > 1:
        # Second section is Key Projects
        projects_text = sections[1].replace("Key Projects in the Codebase:", "").strip()

        # Third section is Topic Connections
        if len(sections) > 2:
            connections_text = sections[2].replace("Topic Connections:", "").strip()
            for line in connections_text.split('\n'):
                line = line.strip()
                if line.startswith('-') or line.startswith('*'):
                    topic_connections.append(line[1:].strip())
                elif line and not line.isspace():
                    topic_connections.append(line.strip())

    topics = []
    current_topic = None

    for line in projects_text.split('\n'):
        line = line.strip()
        if not line:
            continue

        # Main topic (e.g., "1. Topic: Project Alpha – This ...")
        if line[0].isdigit() and '. ' in line[:10]:
            topic_data = line[line.find('. ') + 2:].strip()

            topic_name = ""
            topic_summary = ""
            topic_files = []

            if " – " in topic_data:
                parts = topic_data.split(" – ", 1)
                topic_name = parts[0].replace("Topic:", "").strip()
                rest = parts[1]

                if "Files:" in rest:
                    summary_files = rest.split("Files:", 1)
                    topic_summary = summary_files[0].strip()
                    if topic_summary.endswith('.'):
                        topic_summary = topic_summary[:-1]
                    files_part = summary_files[1].strip()
                    if files_part.endswith('.'):
                        files_part = files_part[:-1]
                    topic_files = [f.strip() for f in files_part.split(",") if f.strip()]
                else:
                    topic_summary = rest
            else:
                topic_name = topic_data

            current_topic = {
                "topic": topic_name,
                "summary": topic_summary,
                "files": topic_files,
                "sub_topics": []
            }
            topics.append(current_topic)

        # Sub-topic (e.g., "1.1 Sub-Topic: Module X – This ...")
        elif current_topic and line[0].isdigit() and '.' in line[:5] and line[line.find('.') + 1].isdigit():
            subtopic_data = line[line.find(' ') + 1:].strip()

            subtopic_name = ""
            subtopic_summary = ""
            subtopic_files = []

            if " – " in subtopic_data:
                parts = subtopic_data.split(" – ", 1)
                subtopic_name = parts[0].replace("Sub-Topic:", "").strip()
                rest = parts[1]

                if "Files:" in rest:
                    summary_files = rest.split("Files:", 1)
                    subtopic_summary = summary_files[0].strip()
                    if subtopic_summary.endswith('.'):
                        subtopic_summary = subtopic_summary[:-1]
                    files_part = summary_files[1].strip()
                    if files_part.endswith('.'):
                        files_part = files_part[:-1]
                    subtopic_files = [f.strip() for f in files_part.split(",") if f.strip()]
                else:
                    subtopic_summary = rest
            else:
                subtopic_name = subtopic_data

            current_topic["sub_topics"].append({
                "sub_topic": subtopic_name,
                "summary": subtopic_summary,
                "files": subtopic_files
            })

    return {
        "codebase_documentation": {
            "overall_summary": overall_summary,
            "topics": topics,
            "topic_connections": topic_connections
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
