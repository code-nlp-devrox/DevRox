import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

class ResultFusion:
    """
    A class that handles the fusion of search results from different search mechanisms
    (BM25, Vector, and Cypher) to create a more relevant combined result set with improved
    duplicate detection and handling.
    """

    def __init__(self, small_llm=None):
        self.weights = {
            "bm25": 0.3,
            "vector": 0.3,
            "cypher": 0.4
        }
        self.small_llm = small_llm

    def normalize_scores(self, results, search_type):
        """
        Normalize scores within a result set to be between 0 and 1.
        """
        if not results:
            return []

        # Extract scores based on search type
        if search_type == "bm25":
            scores = [
                float(r.get("metadata", {}).get("combined_score", 0))
                for r in results if r.get("metadata")
            ]
        elif search_type == "vector":
            scores = [
                float(r.get("metadata", {}).get("vector_score", 0))
                for r in results if r.get("metadata")
            ]
        elif search_type == "cypher":
            # Cypher results might not have explicit scores, so we'll assign linearly decreasing scores
            scores = [1.0 - (i * 0.1) for i in range(len(results))]
            scores = [max(0.1, s) for s in scores]  # Ensure minimum score
        else:
            scores = [0.0] * len(results)

        # Normalize scores if we have non-zero max
        max_score = max(scores) if scores and max(scores) > 0 else 1.0
        if max_score > 0:
            normalized_scores = [s / max_score for s in scores]
        else:
            normalized_scores = [0.0] * len(scores)

        # Attach normalized scores back to results
        for i, result in enumerate(results):
            if i < len(normalized_scores):
                if not result.get("metadata"):
                    result["metadata"] = {}
                result["metadata"]["normalized_score"] = normalized_scores[i]

        return results

    def _get_normalized_path(self, file_path):
        """
        Normalize a file path for better duplicate detection.
        Handles cases where the same file might have slightly different path representations.
        """
        if not file_path or not isinstance(file_path, str):
            return ""

        # Remove leading ./ or / if present
        path = file_path.lstrip('./').lstrip('/')

        # Take just the actual filename in case paths differ
        if '/' in path:
            filename = path.split('/')[-1]
            return filename

        return path

    def _calculate_content_similarity(self, content1, content2):
        """
        Calculate similarity between two content strings.
        Returns a float between 0 (completely different) and 1 (identical).
        Uses a simple approach based on character overlaps.
        """
        if not content1 or not content2:
            return 0.0

        # Convert both to lowercase for better comparison
        c1 = content1.lower()
        c2 = content2.lower()

        # Get a set of character 3-grams for each content
        def get_trigrams(text):
            return set(text[i:i + 3] for i in range(len(text) - 2))

        trigrams1 = get_trigrams(c1)
        trigrams2 = get_trigrams(c2)

        # Calculate Jaccard similarity
        if not trigrams1 or not trigrams2:
            return 0.0

        intersection = len(trigrams1.intersection(trigrams2))
        union = len(trigrams1.union(trigrams2))

        return intersection / union if union > 0 else 0.0

    def _results_are_duplicates(self, result1, result2, content_similarity_threshold=0.8):
        """
        Enhanced duplicate detection that goes beyond simple path matching.
        Considers:
        1. Normalized file paths
        2. Content similarity
        3. Content hash matching
        """
        # First check normalized path
        path1 = self._get_normalized_path(result1.get("source", ""))
        path2 = self._get_normalized_path(result2.get("source", ""))

        # If normalized paths match and they're not empty, they're duplicates
        if path1 and path1 == path2:
            return True

        # Check for path in metadata as a fallback
        metadata1 = result1.get("metadata", {})
        metadata2 = result2.get("metadata", {})

        meta_path1 = self._get_normalized_path(metadata1.get("file_path", ""))
        meta_path2 = self._get_normalized_path(metadata2.get("file_path", ""))

        if meta_path1 and meta_path1 == meta_path2:
            return True

        # Content-based similarity check - this is our new powerful deduplication method
        content1 = result1.get("content", "")
        content2 = result2.get("content", "")

        # Skip very short content
        if len(content1) < 50 or len(content2) < 50:
            return False

        # First check a quick hash of the first 1000 chars - if identical, they're duplicates
        content_start1 = content1[:1000] if len(content1) > 1000 else content1
        content_start2 = content2[:1000] if len(content2) > 1000 else content2

        if hash(content_start1) == hash(content_start2):
            return True

        # For more nuanced detection, calculate similarity score
        similarity = self._calculate_content_similarity(content1, content2)
        return similarity > content_similarity_threshold

    def _deduplicate_results_with_llm(self, all_results, original_query=None):
        """
        Use the small_llm to identify and remove duplicates and irrelevant results.
        Returns a filtered list of results.
        """
        if not self.small_llm or not all_results:
            return all_results

        # First apply basic deduplication to reduce LLM input size
        basic_unique_results = []
        seen_content_hashes = set()
        for result in all_results:
            content = result.get("content", "")
            if not content:
                continue
                
            content_hash = hash(content[:1000]) # Use first 1000 chars for quick hash
            if content_hash not in seen_content_hashes:
                seen_content_hashes.add(content_hash)
                basic_unique_results.append(result)
        
        logger.info(f"Basic deduplication: {len(basic_unique_results)} unique results from {len(all_results)} total")
        
        # If we have too many results, LLM might struggle, so limit
        if len(basic_unique_results) <= 3:
            logger.info("Too few results for LLM deduplication, skipping")
            return basic_unique_results
            
        # Prepare prompt for LLM deduplication and relevance filtering
        dedup_prompt = """
        You are an expert code analyst helping filter search results.
        """
        
        # Include the original query if available
        if original_query:
            logger.info(f"Including original query in LLM deduplication: '{original_query}'")
            dedup_prompt += f"""
        User Query: {original_query}
        
        Below are code search results. For each result, evaluate:
        1. If it's a duplicate of any previous result (even if paths differ but content is similar)
        2. If it's relevant to answering the user query
        """
        else:
            dedup_prompt += """
        Below are code search results. For each result:
        1. Identify if it's a duplicate of any previous result (even if paths differ but content is similar)
        2. Identify if it's completely irrelevant to a typical code query
        """
        
        dedup_prompt += """
        For each result, respond with ONLY:
        KEEP - if the result should be kept (relevant and unique)
        DUPLICATE - if the result is a duplicate of an earlier result
        IRRELEVANT - if the result is irrelevant to the query
        
        Use EXACTLY this format for each result, one per line:
        RESULT #: KEEP/DUPLICATE/IRRELEVANT
        
        Here are the results:
        """
        
        # Add truncated result content to the prompt
        for i, result in enumerate(basic_unique_results):
            source = result.get("source", "unknown")
            content = result.get("content", "")
            # Truncate content to avoid token limits
            if len(content) > 500:
                content = content[:500] + "... [content truncated]"
                
            dedup_prompt += f"\n--- RESULT {i+1} (from {source}) ---\n{content}\n--- END RESULT {i+1} ---\n"
        
        try:
            # Get LLM response
            logger.info(f"Sending {len(basic_unique_results)} results to LLM for deduplication/relevance filtering")
            response = self.small_llm.invoke(dedup_prompt)
            content = response.content if hasattr(response, "content") else str(response)
            
            # Process the decisions
            decisions = {}
            keep_indices = []
            lines = content.strip().split('\n')
            
            logger.info(f"LLM returned {len(lines)} decision lines")
            
            for line in lines:
                line = line.strip()
                # Match patterns like "RESULT 1: KEEP" or "1: KEEP" or "Result 1: KEEP"
                if not line or ":" not in line:
                    continue
                    
                # Try to extract result number and decision
                try:
                    parts = line.split(":", 1)
                    left_part = parts[0].lower()
                    if "result" in left_part:
                        result_num = int(''.join(filter(str.isdigit, left_part)))
                    else:
                        result_num = int(''.join(filter(str.isdigit, left_part)))
                        
                    decision = parts[1].strip().upper()
                    
                    # Convert to 0-based index
                    result_idx = result_num - 1
                    
                    if 0 <= result_idx < len(basic_unique_results):
                        decisions[result_idx] = decision
                        source = basic_unique_results[result_idx].get("source", "unknown")
                        logger.info(f"Result {result_num} ({source}): {decision}")
                        
                        if "KEEP" in decision:
                            keep_indices.append(result_idx)
                except Exception as e:
                    logger.error(f"Error parsing decision line '{line}': {e}")
                    continue
            
            # If we have keeps, return only those results
            if keep_indices:
                logger.info(f"LLM decided to keep {len(keep_indices)} results")
                kept_results = [basic_unique_results[i] for i in keep_indices]
                
                # Add the decision to metadata
                for i, result in enumerate(kept_results):
                    if not result.get("metadata"):
                        result["metadata"] = {}
                    result["metadata"]["llm_decision"] = "KEEP"
                
                return kept_results
                
            # Otherwise fall back to basic deduplication
            logger.warning("No KEEP decisions from LLM, falling back to basic deduplication")
            return basic_unique_results
            
        except Exception as e:
            logger.error(f"Error in LLM deduplication: {e}")
            # Fall back to basic deduplication
            return basic_unique_results

    def fuse_results(self, grouped_results):
        """
        Combine results from different search mechanisms with appropriate weighting.
        Returns the top combined results with duplicates removed using enhanced detection.
        """
        all_results = []
        
        # Extract original query if available
        original_query = grouped_results.pop("original_query", None)

        # Normalize scores within each result type
        for search_type, results in grouped_results.items():
            if search_type not in self.weights or "error" in search_type:
                continue

            normalized_results = self.normalize_scores(results, search_type)

            # Apply search type weight and add to combined results
            for result in normalized_results:
                source = result.get("source", "")
                # Skip error or empty results
                if "error" in source.lower() or "no_results" in source.lower() or not source:
                    continue

                # Calculate weighted score
                norm_score = result.get("metadata", {}).get("normalized_score", 0.0)
                weighted_score = norm_score * self.weights[search_type]

                # Add to all results with search type info
                all_results.append({
                    "source": source,
                    "content": result.get("content", ""),
                    "metadata": result.get("metadata", {}),
                    "search_type": search_type,
                    "weighted_score": weighted_score
                })

        # First use LLM-based deduplication and relevance filtering if available
        if self.small_llm:
            all_results = self._deduplicate_results_with_llm(all_results, original_query)

        # Enhanced duplicate removal with improved content similarity detection
        unique_results = []
        duplicate_count = 0

        for result in all_results:
            is_duplicate = False
            for i, existing in enumerate(unique_results):
                if self._results_are_duplicates(result, existing):
                    is_duplicate = True
                    duplicate_count += 1
                    # If new result has higher score, replace the existing one
                    if result["weighted_score"] > existing["weighted_score"]:
                        unique_results[i] = result
                        # Add the source type to metadata for tracking
                        unique_results[i]["metadata"]["merged_from"] = existing.get("search_type", "unknown")
                    else:
                        # Add this source type to the existing result's metadata for tracking
                        if "merged_from" not in existing["metadata"]:
                            existing["metadata"]["merged_from"] = result.get("search_type", "unknown")
                    break

            if not is_duplicate:
                unique_results.append(result)

        logger.info(
            f"Results fusion: {len(unique_results)} unique results from {len(all_results)} total (removed {duplicate_count} duplicates)")

        # Sort by weighted score
        unique_results.sort(key=lambda x: x["weighted_score"], reverse=True)

        return unique_results

    def generate_merged_content(self, results):
        """
        When we have duplicate results from different search methods,
        merge their content to create a more comprehensive result.
        """
        # Group results by normalized path
        path_groups = {}
        for result in results:
            norm_path = self._get_normalized_path(result.get("source", ""))
            if not norm_path:
                # Fallback to metadata path
                norm_path = self._get_normalized_path(result.get("metadata", {}).get("file_path", ""))

            if norm_path:
                if norm_path not in path_groups:
                    path_groups[norm_path] = []
                path_groups[norm_path].append(result)

        # For each group, merge content from different search types
        merged_results = []
        for path, group in path_groups.items():
            if len(group) == 1:
                merged_results.append(group[0])
                continue

            # Sort by search type priority: BM25 > Vector > Cypher
            search_priority = {"bm25": 0, "vector": 1, "cypher": 2}
            group.sort(key=lambda x: search_priority.get(x.get("search_type", ""), 999))

            # Take highest scoring result as base
            base_result = max(group, key=lambda x: x.get("weighted_score", 0))

            # Combine metadata from all sources
            combined_metadata = {}
            for r in group:
                combined_metadata.update(r.get("metadata", {}))

            # Combine content (taking the most detailed parts from each)
            content_parts = {}
            for r in group:
                search_type = r.get("search_type", "")
                content = r.get("content", "")

                # Extract different parts based on markers
                if "Documentation:" in content:
                    doc_parts = content.split("Documentation:", 1)
                    if len(doc_parts) > 1:
                        content_parts["documentation"] = doc_parts[1].split("\n\n", 1)[0]

                if "Code:" in content:
                    code_parts = content.split("Code:", 1)
                    if len(code_parts) > 1:
                        content_parts["code"] = code_parts[1]

                # For BM25, file information is valuable
                if search_type == "bm25" and "File:" in content:
                    file_parts = content.split("File:", 1)
                    if len(file_parts) > 1:
                        content_parts["file_info"] = file_parts[1].split("\n\n", 1)[0]

                # For Cypher, structural information is valuable
                if search_type == "cypher":
                    content_parts["structure"] = content

            # Build merged content
            merged_content = []

            if "file_info" in content_parts:
                merged_content.append(f"File:{content_parts['file_info']}")

            if "documentation" in content_parts:
                merged_content.append(f"Documentation:{content_parts['documentation']}")

            if "code" in content_parts:
                merged_content.append(f"Code:{content_parts['code']}")

            if "structure" in content_parts and "cypher" in [r.get("search_type") for r in group]:
                merged_content.append(f"Structure Information:\n{content_parts['structure']}")

            # Create merged result
            merged_result = {
                "source": base_result["source"],
                "content": "\n\n".join(merged_content),
                "metadata": combined_metadata,
                "search_type": "merged",
                "weighted_score": base_result["weighted_score"] * 1.1,  # Boost merged results slightly
                "original_types": [r.get("search_type") for r in group]
            }

            merged_results.append(merged_result)

        # Sort by weighted score
        merged_results.sort(key=lambda x: x["weighted_score"], reverse=True)

        return merged_results

    def format_results(self, fused_results, max_results=10):
        """
        Format the fused results for presentation to the user.
        Prioritizes showing the most relevant information.
        """
        # First merge content from different search methods for the same file
        merged_results = self.generate_merged_content(fused_results)

        # Limit to top results
        top_results = merged_results[:max_results]

        formatted_results = []
        llm_filtered = any(r.get("metadata", {}).get("llm_decision") == "KEEP" for r in top_results)
        
        for i, result in enumerate(top_results):
            source = result["source"]
            content = result["content"]
            search_type = result.get("search_type", "unknown")
            score = result.get("weighted_score", 0.0)
            llm_decision = result.get("metadata", {}).get("llm_decision", "")

            # Prepare the header based on search type
            if search_type == "merged":
                original_types = result.get("original_types", [])
                type_str = "+".join([t.upper() for t in original_types])
                formatted = f"Result {i + 1}: {source} (via {type_str}, score: {score:.2f})"
            else:
                # If there's information about merged sources, show it
                merged_from = result.get("metadata", {}).get("merged_from", "")
                if merged_from:
                    formatted = f"Result {i + 1}: {source} (via {search_type.upper()}+{merged_from.upper()}, score: {score:.2f})"
                else:
                    formatted = f"Result {i + 1}: {source} (via {search_type.upper()}, score: {score:.2f})"
            
            # Add LLM decision info if available
            if llm_decision:
                formatted += f" [LLM: {llm_decision}]"
                
            formatted += "\n" + content

            formatted_results.append(formatted)

        result_text = "\n\n" + "\n\n".join(formatted_results)
        
        # Add a note about LLM filtering if it was performed
        if llm_filtered and self.small_llm:
            result_text += "\n\nNote: Results were filtered using LLM-based deduplication and relevance filtering."
            
        return result_text

