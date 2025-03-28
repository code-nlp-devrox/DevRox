import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)
from typing import List, Optional, Dict, Any, Annotated, Union, Literal, TypedDict
from pydantic import BaseModel, Field

class SearchResult(BaseModel):
    """Container for search results."""
    source: str = Field(description="Source of the search result")
    content: str = Field(description="Content of the search result")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Additional metadata")

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "content": self.content,
            "metadata": self.metadata or {}
        }
class ContentSummarizer:
    """
    Utility class to summarize content from different search methods
    while preserving all useful information.
    """

    def __init__(self, llm):
        self.llm = llm

    def summarize_for_query(self, search_results, query, search_type):
        """
        Summarize search results in the context of the user query.
        Different search types have different summarization approaches.
        """
        if not search_results:
            return search_results

        if search_type == "bm25":
            return self._summarize_bm25_results(search_results, query)
        elif search_type == "vector":
            return self._summarize_vector_results(search_results, query)
        elif search_type == "cypher":
            return self._summarize_cypher_results(search_results, query)
        else:
            return search_results

    def _summarize_bm25_results(self, results, query):
        """
        Summarize BM25 results, focusing on filename matches and relevant documentation.
        Preserves all useful info, especially code snippets that relate to the query.
        """
        summarized_results = []

        for result in results:
            # Skip already summarized results or error messages
            if result.source.startswith("bm25_") or not result.content:
                summarized_results.append(result)
                continue

            try:
                content = result.content
                metadata = result.metadata or {}

                # For short content, skip summarization
                if len(content) < 1000:
                    summarized_results.append(result)
                    continue

                # Extract code and documentation sections
                code_sections = []
                doc_sections = []

                if "Code Preview:" in content:
                    parts = content.split("Code Preview:")
                    if len(parts) > 1:
                        code_sections.append("Code Preview:" + parts[1])

                if "Documentation:" in content:
                    parts = content.split("Documentation:")
                    if len(parts) > 1:
                        doc_part = parts[1].split("\n\n", 1)[0] if "\n\n" in parts[1] else parts[1]
                        doc_sections.append("Documentation:" + doc_part)

                # If we've extracted both code and documentation, summarize only the documentation
                if code_sections and doc_sections and len(doc_sections[0]) > 500:
                    summary_prompt = f"""
You are an expert code analyst. Summarize the following documentation to better answer this query: "{query}"
Focus on summarizing only the documentation to be more concise, but preserve all information relevant to the query.
Keep all code snippets intact.

{doc_sections[0]}
"""
                    response = self.llm.invoke(summary_prompt)
                    summarized_doc = response.content.strip()

                    # Reconstruct the content with file info, summarized documentation, and original code
                    file_info = content.split("Documentation:", 1)[0] if "Documentation:" in content else ""
                    new_content = f"{file_info}\nDocumentation: {summarized_doc}\n\n{code_sections[0]}"

                    # Create new result with summarized content
                    summarized_result = SearchResult(
                        source=result.source,
                        content=new_content,
                        metadata={**metadata, "summarized": True}
                    )
                    summarized_results.append(summarized_result)
                else:
                    # If we can't clearly separate document and code, keep original
                    summarized_results.append(result)

            except Exception as e:
                # On error, keep original result
                logging.error(f"Error summarizing BM25 result: {e}")
                summarized_results.append(result)

        return summarized_results

    def _summarize_vector_results(self, results, query):
        """
        Summarize vector search results, focusing on relevant code snippets and their meaning.
        Preserves all useful info, especially code that answers the query.
        """
        summarized_results = []

        for result in results:
            # Skip already summarized results or error messages
            if result.source.startswith("vector_") or not result.content:
                summarized_results.append(result)
                continue

            try:
                content = result.content
                metadata = result.metadata or {}

                # For short content, skip summarization
                if len(content) < 1000:
                    summarized_results.append(result)
                    continue

                # Vector results often have large code blocks - we need to identify relevant parts
                summary_prompt = f"""
You are an expert code analyst. Given a query and a code file, extract and highlight ONLY the most relevant parts 
to answer the query. Your response should:

1. Identify key functions/classes/methods that answer the query
2. Maintain the full signature and important code of these elements
3. Provide a brief description of what each element does related to the query
4. Do not remove any imports or critical definition code

Query: "{query}"

File content:
{content}

Format your response to keep the file path at the top, followed by your extracted relevant code sections with brief explanations.
"""
                response = self.llm.invoke(summary_prompt)
                summarized_content = response.content.strip()

                # Create new result with summarized content
                summarized_result = SearchResult(
                    source=result.source,
                    content=summarized_content,
                    metadata={**metadata, "summarized": True}
                )
                summarized_results.append(summarized_result)

            except Exception as e:
                # On error, keep original result
                logging.error(f"Error summarizing vector result: {e}")
                summarized_results.append(result)

        return summarized_results

    def _summarize_cypher_results(self, results, query):
        """
        Summarize Cypher results, focusing on structural relationships.
        Cypher results are often already concise, so this focuses on clarifying relationships.
        """
        summarized_results = []

        for result in results:
            # Skip already summarized results or error messages
            if result.source.startswith("cypher_") or not result.content:
                summarized_results.append(result)
                continue

            try:
                content = result.content
                metadata = result.metadata or {}

                # Extract the original Cypher query if available
                original_query = metadata.get("query", "")

                # For short content or if it's already well-formatted, skip summarization
                if len(content) < 500 or "No results found" in content:
                    summarized_results.append(result)
                    continue

                # Cypher results can be verbose - enhance them with query-focused interpretation
                summary_prompt = f"""
You are an expert in code graph analysis. Review this Cypher query result and enhance it for the user query: "{query}"

Original Cypher query: {original_query}

Query result:
{content}

Create a short summary at the beginning that explains what these results show in relation to the query.
Then organize the results clearly, preserving ALL relationships and specific module/class/function names.
"""
                response = self.llm.invoke(summary_prompt)
                summarized_content = response.content.strip()

                # Create new result with summarized content
                summarized_result = SearchResult(
                    source=result.source,
                    content=summarized_content,
                    metadata={**metadata, "summarized": True}
                )
                summarized_results.append(summarized_result)

            except Exception as e:
                # On error, keep original result
                logging.error(f"Error summarizing Cypher result: {e}")
                summarized_results.append(result)

        return summarized_results
