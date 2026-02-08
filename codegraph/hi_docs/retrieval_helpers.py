import os
import logging
from typing import Dict, Any, List
from neo4j import GraphDatabase

logger = logging.getLogger(__name__)

# -------------- Neo4j retrieval helpers --------------

def get_module_info(driver, node_id: int) -> Dict[str, Any]:
    query = f"""
    MATCH (m:MODULE)
    WHERE id(m) = {node_id}
    RETURN m.file_path AS file_path, m.code AS code, m.documentation AS documentation
    """
    try:
        with driver.session() as session:
            result = session.run(query)
            record = result.single()
            if record:
                return {
                    "file_path": record["file_path"],
                    "code": record.get("code", ""),
                    "documentation": record.get("documentation", "")
                }
    except Exception as e:
        logger.error(f"Error retrieving module info for node_id {node_id}: {e}")
    return {}


def get_repository_info(driver) -> Dict[str, Any]:
    query = """
    MATCH (r:REPOSITORY)
    RETURN r.name AS name, r.url AS url, r.branch AS branch, 
           r.language AS language, r.file_count AS file_count,
           r.`high-level documentation` AS high_level_doc
    LIMIT 1
    """
    try:
        with driver.session() as session:
            result = session.run(query)
            record = result.single()
            if record:
                return {
                    "name": record.get("name", ""),
                    "url": record.get("url", ""),
                    "branch": record.get("branch", ""),
                    "language": record.get("language", ""),
                    "file_count": record.get("file_count", 0),
                    "high_level_doc": record.get("high_level_doc", "")
                }
    except Exception as e:
        logger.error(f"Error retrieving repository info: {e}")
    return {}


def get_module_dependencies(driver, file_path: str) -> List[Dict[str, Any]]:
    query = """
    MATCH (m:MODULE {file_path: $file_path})-[:DEPENDS_ON]->(dep:MODULE)
    RETURN dep.file_path AS dependency_path
    """
    dependencies = []
    try:
        with driver.session() as session:
            result = session.run(query, file_path=file_path)
            for record in result:
                dependencies.append({"file_path": record["dependency_path"]})
    except Exception as e:
        logger.error(f"Error retrieving dependencies for {file_path}: {e}")
    return dependencies


def get_module_classes_and_functions(driver, file_path: str) -> Dict[str, List[str]]:
    classes_query = """
    MATCH (m:MODULE {file_path: $file_path})-[:CONTAINS]->(c:CLASS)
    RETURN c.name AS class_name
    """
    functions_query = """
    MATCH (m:MODULE {file_path: $file_path})-[:CONTAINS]->(f:FUNCTION)
    RETURN f.name AS function_name
    """

    result = {"classes": [], "functions": []}
    try:
        with driver.session() as session:
            classes_result = session.run(classes_query, file_path=file_path)
            for record in classes_result:
                result["classes"].append(record["class_name"])

            functions_result = session.run(functions_query, file_path=file_path)
            for record in functions_result:
                result["functions"].append(record["function_name"])
    except Exception as e:
        logger.error(f"Error retrieving classes and functions for {file_path}: {e}")

    return result


def get_filewise_documentation(driver, file_paths):
    """
    Retrieve filewise documentation from Neo4j for the specified file paths.
    
    Args:
        driver: Neo4j driver
        file_paths: List of file paths to get documentation for
        
    Returns:
        Dictionary mapping file paths to their documentation
    """
    docs = {}
    try:
        with driver.session() as session:
            query = """
            MATCH (m:MODULE)
            WHERE m.file_path IN $file_paths AND m.documentation IS NOT NULL
            RETURN m.file_path AS file_path, m.documentation AS documentation
            """
            result = session.run(query, {"file_paths": file_paths})
            
            for record in result:
                file_path = record["file_path"]
                documentation = record["documentation"]
                if documentation:
                    docs[file_path] = documentation
                    
        return docs
    except Exception as e:
        logger.error(f"Error getting filewise documentation: {e}")
        return {} 