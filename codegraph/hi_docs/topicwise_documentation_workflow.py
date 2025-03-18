import json
import logging
import os
from typing import Dict, Any

import boto3

#import sys
#sys.path.append("/Users/arjungathwala/DevRox/DevRox")

from langgraph.graph import START, END, StateGraph
from codegraph.chatbot.src.bot.reflection_bot import get_bot
from dotenv import load_dotenv
from codegraph.chatbot.vector_index import index_module_documentation

load_dotenv()
# Configure logging.
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# S3 config
COGNITO_USER_ID = os.getenv("COGNITO_USER_ID")
s3_bucket = os.getenv("S3_BUCKET_NAME")
REPO_NAME = os.getenv(f"REPO_NAME")
REPO_OWNER = os.getenv(f"REPO_OWNER")
s3_prefix = f"{COGNITO_USER_ID}/{REPO_NAME}/{REPO_OWNER}/codebase/subtopic_reports.json"

def load_nested_summary(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Loads the nested documentation JSON from S3.
    The JSON file (created previously) is expected at 'codebase/nested_topics_summary.json'.
    """
    s3_bucket = os.environ.get("S3_BUCKET")
    s3_key = "codebase/nested_topics_summary.json"
    if not s3_bucket:
        logger.error("S3_BUCKET environment variable not set.")
        state["nested_summary"] = {}
        return state

    s3_client = boto3.client("s3")
    try:
        response = s3_client.get_object(Bucket=s3_bucket, Key=s3_key)
        content = response["Body"].read().decode("utf-8")
        nested_summary = json.loads(content)
        state["nested_summary"] = nested_summary.get("codebase_documentation", {})
        logger.info("Loaded nested documentation from S3.")
    except Exception as e:
        logger.error(f"Error loading nested summary from S3: {e}")
        state["nested_summary"] = {}
    return state


def generate_subtopic_reports(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Iterates through each topic and its sub-topics in the nested documentation and,
    for each sub-topic, calls the ReflectionBot to generate a detailed report.
    The prompt includes:
      - The overall summary.
      - The topic title and summary.
      - The sub-topic title, summary, and associated files.
    The generated report is stored in a nested dictionary under state["subtopic_reports"].
    """
    nested_summary = state.get("nested_summary", {})
    overall_summary = nested_summary.get("overall_summary", "")
    topics = nested_summary.get("topics", [])

    reflection_bot = get_bot()
    reports = {}  # structure: { topic_title: { sub_topic_title: report } }

    for topic in topics:
        topic_title = topic.get("topic", "Unknown Topic")
        topic_summary = topic.get("summary", "")
        # Initialize container for this topic.
        reports.setdefault(topic_title, {})

        for sub in topic.get("sub_topics", []):
            sub_title = sub.get("sub_topic", "Unknown Sub-Topic")
            sub_summary = sub.get("summary", "")
            sub_files = ", ".join(sub.get("files", []))
            prompt = (
                f"Overall Codebase Summary:\n{overall_summary}\n\n"
                f"Topic: {topic_title} – {topic_summary}\n"
                f"Sub-Topic: {sub_title} – {sub_summary}\n"
                f"Associated Files: {sub_files}\n\n"
                "Please generate a detailed report for this sub-topic. "
                "Include an analysis of its role within the overall codebase, key functionalities, "
                "and any potential improvements or notable features. "
                "Format your answer in markdown with clear headings."
            )
            try:
                report = reflection_bot.analyze(prompt)
                reports[topic_title][sub_title] = report
                logger.info(f"Generated report for sub-topic '{sub_title}' under topic '{topic_title}'.")
            except Exception as e:
                logger.error(f"Error generating report for sub-topic '{sub_title}': {e}")
                reports[topic_title][sub_title] = f"Error: {e}"

    state["subtopic_reports"] = reports
    return state


def store_subtopic_reports(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Stores the generated sub-topic reports as a JSON file in S3 under the key 'codebase/subtopic_reports.json'.
    """

    s3_client = boto3.client("s3")
    reports = state.get("subtopic_reports", {})
    try:
        s3_client.put_object(
            Bucket=s3_bucket,
            Key=s3_prefix,
            Body=json.dumps(reports, indent=2).encode("utf-8")
        )
        logger.info(f"Uploaded sub-topic reports to s3://{s3_bucket}/{s3_prefix}")
    except Exception as e:
        logger.error(f"Error uploading sub-topic reports to S3: {e}")
    return state


# --- Build the LangGraph State Graph for Sub-Topic Report Generation ---

class SubTopicReportWorkflow:
    def __init__(self):
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        builder = StateGraph(dict)
        builder.add_node("load_nested_summary", load_nested_summary)
        builder.add_node("generate_subtopic_reports", generate_subtopic_reports)
        builder.add_node("store_subtopic_reports", store_subtopic_reports)
        builder.add_node("end", lambda state: state)

        builder.add_edge(START, "load_nested_summary")
        builder.add_edge("load_nested_summary", "generate_subtopic_reports")
        builder.add_edge("generate_subtopic_reports", "store_subtopic_reports")
        builder.add_edge("store_subtopic_reports", "end")

        return builder.compile()

    def run(self) -> Dict[str, Any]:
        initial_state = {}
        final_state = None
        for state in self.graph.stream(initial_state, stream_mode="values"):
            final_state = state
        return final_state


# --- Main Execution ---

if __name__ == "__main__":
    workflow = SubTopicReportWorkflow()
    final_state = workflow.run()
    reports = final_state.get("subtopic_reports", {})
    logger.info("Final Sub-Topic Reports:")
    logger.info(json.dumps(reports, indent=2))
    logger.info("Indexing Filewise Documentation")
    index_module_documentation()
    logger.info("Filewise Documentation Complete")
