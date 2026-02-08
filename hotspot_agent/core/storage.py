"""
Supabase storage client for Hotspot Agent.

Handles all database operations:
- Projects management
- Code chunks storage with embeddings
- Rules and questions storage
- Agent memory persistence
"""

import logging
from datetime import datetime
from typing import Optional
from uuid import UUID

from supabase import create_client, Client

from hotspot_agent.core.config import HotspotConfig
from hotspot_agent.core.types import Chunk

logger = logging.getLogger(__name__)


class SupabaseStorage:
    """
    Supabase storage client for Hotspot Agent.

    Handles CRUD operations for:
    - projects
    - code_chunks
    - rules
    - questions
    - agent_memory
    """

    def __init__(self, config: Optional[HotspotConfig] = None):
        """
        Initialize the storage client.

        Args:
            config: Hotspot configuration
        """
        self.config = config or HotspotConfig.from_env()
        self._client: Optional[Client] = None

    @property
    def client(self) -> Client:
        """Lazy initialization of Supabase client."""
        if self._client is None:
            self._client = create_client(
                self.config.supabase_url,
                self.config.supabase_service_key,
            )
        return self._client

    # =========================================================================
    # PROJECTS
    # =========================================================================

    def create_project(
        self,
        user_id: str,
        repo_owner: str,
        repo_name: str,
        branch: str = "main",
    ) -> dict:
        """
        Create a new project.

        Args:
            user_id: User identifier
            repo_owner: GitHub repository owner
            repo_name: GitHub repository name
            branch: Branch name

        Returns:
            Created project record
        """
        result = self.client.table("projects").insert({
            "user_id": user_id,
            "repo_owner": repo_owner,
            "repo_name": repo_name,
            "branch": branch,
            "status": "pending",
        }).execute()

        return result.data[0]

    def get_project(self, project_id: str) -> Optional[dict]:
        """
        Get a project by ID.

        Args:
            project_id: Project UUID

        Returns:
            Project record or None
        """
        result = self.client.table("projects").select("*").eq(
            "id", project_id
        ).execute()

        return result.data[0] if result.data else None

    def get_project_by_repo(
        self,
        user_id: str,
        repo_owner: str,
        repo_name: str,
        branch: str = "main",
    ) -> Optional[dict]:
        """
        Get a project by repository info.

        Args:
            user_id: User identifier
            repo_owner: GitHub repository owner
            repo_name: GitHub repository name
            branch: Branch name

        Returns:
            Project record or None
        """
        result = self.client.table("projects").select("*").eq(
            "user_id", user_id
        ).eq("repo_owner", repo_owner).eq("repo_name", repo_name).eq(
            "branch", branch
        ).execute()

        return result.data[0] if result.data else None

    def update_project_status(
        self,
        project_id: str,
        status: str,
        error_message: Optional[str] = None,
        total_files: Optional[int] = None,
        total_chunks: Optional[int] = None,
    ) -> dict:
        """
        Update project status and stats.

        Args:
            project_id: Project UUID
            status: New status
            error_message: Optional error message
            total_files: Optional file count
            total_chunks: Optional chunk count

        Returns:
            Updated project record
        """
        update_data = {
            "status": status,
            "updated_at": datetime.utcnow().isoformat(),
        }

        if error_message is not None:
            update_data["error_message"] = error_message

        if total_files is not None:
            update_data["total_files"] = total_files

        if total_chunks is not None:
            update_data["total_chunks"] = total_chunks

        result = self.client.table("projects").update(update_data).eq(
            "id", project_id
        ).execute()

        return result.data[0]

    def delete_project(self, project_id: str) -> None:
        """
        Delete a project and all associated data.

        Args:
            project_id: Project UUID
        """
        # Cascading delete handles code_chunks, rules, questions, agent_memory
        self.client.table("projects").delete().eq("id", project_id).execute()

    # =========================================================================
    # CODE CHUNKS
    # =========================================================================

    def store_chunks(
        self,
        project_id: str,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        batch_size: Optional[int] = None,
    ) -> int:
        """
        Store code chunks with embeddings.

        Args:
            project_id: Project UUID
            chunks: List of code chunks
            embeddings: List of embedding vectors
            batch_size: Insert batch size

        Returns:
            Number of chunks stored
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings must have same length")

        batch_size = batch_size or self.config.storage_batch_size
        total_stored = 0

        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i : i + batch_size]
            batch_embeddings = embeddings[i : i + batch_size]

            records = [
                {
                    "project_id": project_id,
                    "file_path": chunk.file_path,
                    "language": chunk.language,
                    "content": chunk.content,
                    "line_start": chunk.line_start,
                    "line_end": chunk.line_end,
                    "chunk_type": chunk.chunk_type,
                    "embedding": embedding,
                }
                for chunk, embedding in zip(batch_chunks, batch_embeddings)
            ]

            self.client.table("code_chunks").insert(records).execute()
            total_stored += len(records)

            logger.debug(f"Stored batch: {total_stored}/{len(chunks)} chunks")

        return total_stored

    def delete_project_chunks(self, project_id: str) -> int:
        """
        Delete all chunks for a project.

        Args:
            project_id: Project UUID

        Returns:
            Number of chunks deleted
        """
        result = self.client.table("code_chunks").delete().eq(
            "project_id", project_id
        ).execute()

        return len(result.data)

    def get_chunk(self, chunk_id: str) -> Optional[dict]:
        """
        Get a chunk by ID.

        Args:
            chunk_id: Chunk UUID

        Returns:
            Chunk record or None
        """
        result = self.client.table("code_chunks").select("*").eq(
            "id", chunk_id
        ).execute()

        return result.data[0] if result.data else None

    def get_file_chunks(
        self,
        project_id: str,
        file_path: str,
    ) -> list[dict]:
        """
        Get all chunks for a file.

        Args:
            project_id: Project UUID
            file_path: File path

        Returns:
            List of chunk records ordered by line_start
        """
        result = self.client.table("code_chunks").select("*").eq(
            "project_id", project_id
        ).eq("file_path", file_path).order("line_start").execute()

        return result.data

    # =========================================================================
    # RULES
    # =========================================================================

    def save_rule(
        self,
        project_id: str,
        title: str,
        rule_text: str,
        confidence: float = 0.5,
        evidence: Optional[list[dict]] = None,
        scope: str = "global",
        category: Optional[str] = None,
    ) -> dict:
        """
        Save a discovered rule.

        Args:
            project_id: Project UUID
            title: Rule title
            rule_text: Rule description
            confidence: Confidence score (0-1)
            evidence: List of evidence dicts
            scope: Rule scope (global or file pattern)
            category: Rule category

        Returns:
            Created rule record
        """
        result = self.client.table("rules").insert({
            "project_id": project_id,
            "title": title,
            "rule_text": rule_text,
            "confidence": confidence,
            "evidence": evidence or [],
            "scope": scope,
            "category": category,
            "status": "draft",
        }).execute()

        return result.data[0]

    def get_rules(
        self,
        project_id: str,
        status: Optional[str] = None,
    ) -> list[dict]:
        """
        Get rules for a project.

        Args:
            project_id: Project UUID
            status: Optional status filter

        Returns:
            List of rule records
        """
        query = self.client.table("rules").select("*").eq(
            "project_id", project_id
        )

        if status:
            query = query.eq("status", status)

        result = query.execute()
        return result.data

    def update_rule_status(
        self,
        rule_id: str,
        status: str,
    ) -> dict:
        """
        Update rule status.

        Args:
            rule_id: Rule UUID
            status: New status

        Returns:
            Updated rule record
        """
        result = self.client.table("rules").update({
            "status": status,
            "updated_at": datetime.utcnow().isoformat(),
        }).eq("id", rule_id).execute()

        return result.data[0]

    # =========================================================================
    # QUESTIONS
    # =========================================================================

    def save_question(
        self,
        project_id: str,
        question: str,
        context: Optional[str] = None,
        examples: Optional[list[dict]] = None,
        priority: str = "medium",
    ) -> dict:
        """
        Save a question for human review.

        Args:
            project_id: Project UUID
            question: Question text
            context: Additional context
            examples: List of example dicts
            priority: Question priority

        Returns:
            Created question record
        """
        result = self.client.table("questions").insert({
            "project_id": project_id,
            "question": question,
            "context": context,
            "examples": examples or [],
            "priority": priority,
            "status": "pending",
        }).execute()

        return result.data[0]

    def get_questions(
        self,
        project_id: str,
        status: Optional[str] = None,
    ) -> list[dict]:
        """
        Get questions for a project.

        Args:
            project_id: Project UUID
            status: Optional status filter

        Returns:
            List of question records
        """
        query = self.client.table("questions").select("*").eq(
            "project_id", project_id
        )

        if status:
            query = query.eq("status", status)

        result = query.execute()
        return result.data

    def answer_question(
        self,
        question_id: str,
        answer: str,
        answered_by: str,
    ) -> dict:
        """
        Answer a question.

        Args:
            question_id: Question UUID
            answer: Answer text
            answered_by: User who answered

        Returns:
            Updated question record
        """
        result = self.client.table("questions").update({
            "answer": answer,
            "answered_by": answered_by,
            "status": "answered",
            "answered_at": datetime.utcnow().isoformat(),
        }).eq("id", question_id).execute()

        return result.data[0]

    # =========================================================================
    # AGENT MEMORY
    # =========================================================================

    def save_agent_memory(
        self,
        project_id: str,
        goal: Optional[str] = None,
        iteration: int = 0,
        files_explored: Optional[list[str]] = None,
        understanding: Optional[dict] = None,
        exploration_queue: Optional[list[str]] = None,
        action_history: Optional[list[dict]] = None,
    ) -> dict:
        """
        Save or update agent memory.

        Args:
            project_id: Project UUID
            goal: Current goal
            iteration: Iteration count
            files_explored: List of explored files
            understanding: Understanding dict
            exploration_queue: Queue of items to explore
            action_history: Recent action history

        Returns:
            Saved memory record
        """
        data = {
            "project_id": project_id,
            "updated_at": datetime.utcnow().isoformat(),
        }

        if goal is not None:
            data["goal"] = goal
        if iteration is not None:
            data["iteration"] = iteration
        if files_explored is not None:
            data["files_explored"] = files_explored
        if understanding is not None:
            data["understanding"] = understanding
        if exploration_queue is not None:
            data["exploration_queue"] = exploration_queue
        if action_history is not None:
            # Keep only last 50 actions
            data["action_history"] = action_history[-50:]

        result = self.client.table("agent_memory").upsert(data).execute()
        return result.data[0]

    def get_agent_memory(self, project_id: str) -> Optional[dict]:
        """
        Get agent memory for a project.

        Args:
            project_id: Project UUID

        Returns:
            Memory record or None
        """
        result = self.client.table("agent_memory").select("*").eq(
            "project_id", project_id
        ).execute()

        return result.data[0] if result.data else None

    def clear_agent_memory(self, project_id: str) -> None:
        """
        Clear agent memory for a project.

        Args:
            project_id: Project UUID
        """
        self.client.table("agent_memory").delete().eq(
            "project_id", project_id
        ).execute()
