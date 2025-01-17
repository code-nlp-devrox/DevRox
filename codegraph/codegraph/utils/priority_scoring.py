import os

def get_file_priority_score(file_path, driver):
    """
    Compute a "priority score" for the given file_path.
    Higher scores mean we should generate in-depth docs.
    Example heuristics:
      - in_degree: # of modules depending on this module (from Neo4j)
      - lines_of_code
      - (Placeholder) commits in last 30 days, etc.

    Returns an integer score.
    """

    score = 0

    # A) Lines of Code (simple example)
    loc = count_lines_of_code(file_path)
    if loc > 300:
        score += 2
    elif loc > 100:
        score += 1

    # B) In-degree (modules that depend on this module)
    in_deg = get_in_degree(file_path, driver)
    # If in_deg > 5, this is quite central
    if in_deg > 5:
        score += 3
    elif in_deg > 0:
        score += 1

    # C) Potential for more heuristics:
    # commits_30_days = get_commit_count_last_30_days(file_path)
    # if commits_30_days > 3:
    #     score += 2

    return score


def count_lines_of_code(file_path):
    """Naive line-count. You can do more robust analysis."""
    if not os.path.isfile(file_path):
        return 0
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return sum(1 for _ in f)
    except:
        return 0


def get_in_degree(file_path, driver):
    """Query Neo4j to see how many modules depend on this file's module node."""
    with driver.session() as session:
        query = """
        MATCH (m:MODULE { file_path: $fp })<-[:DEPENDS_ON]-(dep:MODULE)
        RETURN count(dep) as count
        """
        result = session.run(query, {"fp": file_path}).single()
        if result:
            return result["count"]
        return 0
