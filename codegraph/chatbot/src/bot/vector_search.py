# vector_search.py
import os
import logging
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from neo4j import GraphDatabase

logger = logging.getLogger(__name__)

class VectorSearchEngine:
    def __init__(self):
        # Use a lightweight pre-trained model; you can choose another as needed.
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.index = None
        self.module_data = []  # list of dicts holding module details
        self.dimension = self.embedding_model.get_sentence_embedding_dimension()
        self.driver = GraphDatabase.driver(
            os.environ['NEO4J_URI'],
            auth=(os.environ['NEO4J_USER'], os.environ['NEO4J_PASSWORD']),
            max_connection_lifetime=200
        )
        self.build_index()

    def build_index(self):
        """Load all MODULE nodes from Neo4j and build a vector index of (code + description)."""
        try:
            with self.driver.session() as session:
                query = "MATCH (m:MODULE) RETURN m.file_path AS file_path, m.code AS code, m.documentation AS documentation"
                results = session.run(query)
                module_texts = []
                self.module_data = []
                for record in results:
                    file_path = record["file_path"]
                    code = record["code"] or ""
                    description = record["documentation"] or ""
                    text = description # + "\n" + code
                    module_texts.append(text)
                    self.module_data.append({
                        "file_path": file_path,
                        "code": code,
                        "description": description,
                        "text": text
                    })
                if module_texts:
                    embeddings = self.embedding_model.encode(module_texts, show_progress_bar=True)
                    embeddings = np.array(embeddings).astype('float32')
                    self.index = faiss.IndexFlatL2(self.dimension)
                    self.index.add(embeddings)
                    logger.info(f"Built vector index with {len(module_texts)} modules.")
                else:
                    logger.warning("No modules found to build vector index.")
        except Exception as e:
            logger.error(f"Error building vector index: {e}")

    def search(self, query: str, top_k: int = 5):
        """Return the top_k similar modules based on the query text."""
        try:
            query_embedding = self.embedding_model.encode([query])
            query_embedding = np.array(query_embedding).astype('float32')
            distances, indices = self.index.search(query_embedding, top_k)
            results = []
            for idx in indices[0]:
                if idx < len(self.module_data):
                    results.append(self.module_data[idx])
            return results
        except Exception as e:
            logger.error(f"Error during vector search: {e}")
            return []
