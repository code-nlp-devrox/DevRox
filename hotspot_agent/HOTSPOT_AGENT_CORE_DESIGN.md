# Hotspot Agent - Core System Design

A long-running LLM agent that explores codebases, builds understanding, and generates rules.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                            HOTSPOT AGENT                                     │
│                       (Long-running LLM Agent)                               │
│                                                                              │
│   ┌───────────────────────────────────────────────────────────────────┐     │
│   │                        AGENT LOOP                                  │     │
│   │                                                                    │     │
│   │     ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐    │     │
│   │     │ OBSERVE  │ → │  THINK   │ → │   ACT    │ → │  LEARN   │    │     │
│   │     │          │   │  (LLM)   │   │  (Tool)  │   │          │    │     │
│   │     └──────────┘   └──────────┘   └──────────┘   └──────────┘    │     │
│   │          ↑                                             │          │     │
│   │          └─────────────────────────────────────────────┘          │     │
│   └───────────────────────────────────────────────────────────────────┘     │
│                                       │                                      │
│   ┌───────────────────────────────────┼────────────────────────────────┐    │
│   │                                   ▼                                 │    │
│   │   ┌─────────────┐          ┌─────────────┐                         │    │
│   │   │    TOOLS    │          │   MEMORY    │                         │    │
│   │   │             │          │             │                         │    │
│   │   │ • semantic  │          │ • context   │                         │    │
│   │   │ • keyword   │          │ • findings  │                         │    │
│   │   │ • grep      │          │ • queue     │                         │    │
│   │   │ • read      │          │             │                         │    │
│   │   └─────────────┘          └─────────────┘                         │    │
│   └────────────────────────────────────────────────────────────────────┘    │
└────────────────────────────────────┬────────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              SUPABASE                                        │
│                                                                              │
│   ┌─────────────────────────────────────────────────────────────────────┐   │
│   │                         code_chunks                                  │   │
│   │   • content + embedding (vector) + tsvector (BM25)                  │   │
│   │   • Semantic search (pgvector)                                      │   │
│   │   • Keyword search (full-text)                                      │   │
│   │   • Grep search (regex)                                             │   │
│   └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│   ┌───────────────┐   ┌───────────────┐   ┌───────────────┐                │
│   │     rules     │   │   questions   │   │  agent_memory │                │
│   │               │   │               │   │               │                │
│   │ • title       │   │ • question    │   │ • goal        │                │
│   │ • rule_text   │   │ • context     │   │ • iteration   │                │
│   │ • confidence  │   │ • examples    │   │ • understanding               │
│   │ • evidence    │   │ • status      │   │ • queue       │                │
│   └───────────────┘   └───────────────┘   └───────────────┘                │
└────────────────────────────────────┬────────────────────────────────────────┘
                                     │
                                     ▼
                              ┌─────────────┐
                              │ MCP SERVER  │ → AI Coding Tools (Cursor, etc.)
                              └─────────────┘
```

---

## 1. Storage Schema (Supabase)

### Enable Extensions

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

### Code Chunks Table

```sql
CREATE TABLE code_chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project_id UUID NOT NULL,

    -- File info
    file_path TEXT NOT NULL,
    language TEXT,

    -- Content
    content TEXT NOT NULL,
    line_start INT NOT NULL,
    line_end INT NOT NULL,
    chunk_type TEXT,  -- 'whole_file' | 'semantic_chunk'

    -- Semantic search (vector)
    embedding VECTOR(1536),

    -- Keyword search (BM25)
    search_tokens TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('english', content)
    ) STORED,

    -- Metadata
    created_at TIMESTAMP DEFAULT NOW(),

    UNIQUE(project_id, file_path, line_start)
);

-- Vector index (HNSW for better performance)
CREATE INDEX idx_chunks_embedding ON code_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Full-text search index
CREATE INDEX idx_chunks_search ON code_chunks USING gin(search_tokens);

-- Lookup indexes
CREATE INDEX idx_chunks_project ON code_chunks(project_id);
CREATE INDEX idx_chunks_file ON code_chunks(project_id, file_path);
```

### Rules Table

```sql
CREATE TABLE rules (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project_id UUID NOT NULL,

    -- Content
    title TEXT NOT NULL,
    rule_text TEXT NOT NULL,

    -- Confidence & validation
    confidence FLOAT NOT NULL DEFAULT 0.5,
    status TEXT NOT NULL DEFAULT 'draft',  -- 'draft' | 'confirmed' | 'rejected'

    -- Evidence
    evidence JSONB DEFAULT '[]',  -- [{file_path, line, snippet}]
    scope TEXT DEFAULT 'global',  -- 'global' | file pattern

    -- Metadata
    created_at TIMESTAMP DEFAULT NOW(),
    updated_at TIMESTAMP DEFAULT NOW()
);

CREATE INDEX idx_rules_project ON rules(project_id, status);
```

### Questions Table

```sql
CREATE TABLE questions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project_id UUID NOT NULL,

    -- Content
    question TEXT NOT NULL,
    context TEXT,
    examples JSONB DEFAULT '[]',

    -- Status
    status TEXT DEFAULT 'pending',  -- 'pending' | 'answered' | 'dismissed'
    answer TEXT,
    priority TEXT DEFAULT 'medium',

    -- Metadata
    created_at TIMESTAMP DEFAULT NOW()
);

CREATE INDEX idx_questions_project ON questions(project_id, status);
```

### Agent Memory Table

```sql
CREATE TABLE agent_memory (
    project_id UUID PRIMARY KEY,

    -- Goal & progress
    goal TEXT,
    iteration INT DEFAULT 0,

    -- State
    files_explored TEXT[] DEFAULT '{}',
    understanding JSONB DEFAULT '{}',
    exploration_queue TEXT[] DEFAULT '{}',

    -- History (last 50 actions)
    action_history JSONB DEFAULT '[]',

    -- Timestamps
    started_at TIMESTAMP DEFAULT NOW(),
    updated_at TIMESTAMP DEFAULT NOW()
);
```

### Search Functions

```sql
-- Semantic search (vector similarity)
CREATE OR REPLACE FUNCTION search_semantic(
    p_project_id UUID,
    query_embedding VECTOR(1536),
    match_count INT DEFAULT 10
)
RETURNS TABLE (
    id UUID,
    file_path TEXT,
    content TEXT,
    line_start INT,
    line_end INT,
    similarity FLOAT
) AS $$
BEGIN
    RETURN QUERY
    SELECT
        c.id,
        c.file_path,
        c.content,
        c.line_start,
        c.line_end,
        1 - (c.embedding <=> query_embedding) AS similarity
    FROM code_chunks c
    WHERE c.project_id = p_project_id
    ORDER BY c.embedding <=> query_embedding
    LIMIT match_count;
END;
$$ LANGUAGE plpgsql;


-- Keyword search (BM25-style)
CREATE OR REPLACE FUNCTION search_keyword(
    p_project_id UUID,
    query TEXT,
    match_count INT DEFAULT 10
)
RETURNS TABLE (
    id UUID,
    file_path TEXT,
    content TEXT,
    line_start INT,
    line_end INT,
    rank FLOAT
) AS $$
BEGIN
    RETURN QUERY
    SELECT
        c.id,
        c.file_path,
        c.content,
        c.line_start,
        c.line_end,
        ts_rank(c.search_tokens, websearch_to_tsquery('english', query)) AS rank
    FROM code_chunks c
    WHERE c.project_id = p_project_id
      AND c.search_tokens @@ websearch_to_tsquery('english', query)
    ORDER BY rank DESC
    LIMIT match_count;
END;
$$ LANGUAGE plpgsql;


-- Grep search (regex)
CREATE OR REPLACE FUNCTION search_grep(
    p_project_id UUID,
    pattern TEXT,
    file_pattern TEXT DEFAULT '%'
)
RETURNS TABLE (
    id UUID,
    file_path TEXT,
    content TEXT,
    line_start INT,
    line_end INT
) AS $$
BEGIN
    RETURN QUERY
    SELECT
        c.id,
        c.file_path,
        c.content,
        c.line_start,
        c.line_end
    FROM code_chunks c
    WHERE c.project_id = p_project_id
      AND c.file_path LIKE file_pattern
      AND c.content ~* pattern;
END;
$$ LANGUAGE plpgsql;
```

---

## 2. Chunking Strategy

Files ≤500 lines are stored whole. Larger files are chunked at semantic breaks.

```python
WHOLE_FILE_THRESHOLD = 500   # Store whole if ≤500 lines
MAX_CHUNK_SIZE = 500         # Max lines per chunk
CHUNK_OVERLAP = 100          # Overlap between chunks


class CodeChunker:
    """Chunks code files with semantic awareness."""

    SEMANTIC_BREAKS = {
        'python': [r'^class \w+', r'^def \w+', r'^async def \w+'],
        'typescript': [r'^export ', r'^function ', r'^class ', r'^interface ', r'^type \w+ ='],
        'javascript': [r'^export ', r'^function ', r'^class ', r'^const \w+ = \('],
        'go': [r'^func ', r'^type \w+ struct', r'^type \w+ interface'],
        'ruby': [r'^class ', r'^module ', r'^def '],
        'default': [r'^class ', r'^def ', r'^function ', r'^export ']
    }

    def chunk_file(self, file_path: str, content: str, language: str = None) -> list[Chunk]:
        lines = content.split('\n')
        total_lines = len(lines)

        # Small files: store whole
        if total_lines <= WHOLE_FILE_THRESHOLD:
            return [Chunk(
                file_path=file_path,
                content=content,
                line_start=1,
                line_end=total_lines,
                chunk_type='whole_file'
            )]

        # Large files: chunk at semantic breaks
        break_points = self._find_semantic_breaks(lines, language)
        break_points = sorted(set([0] + break_points + [total_lines]))

        chunks = []
        chunk_start = 0

        while chunk_start < total_lines:
            chunk_end = self._find_chunk_end(chunk_start, break_points, total_lines)

            chunks.append(Chunk(
                file_path=file_path,
                content='\n'.join(lines[chunk_start:chunk_end]),
                line_start=chunk_start + 1,
                line_end=chunk_end,
                chunk_type='semantic_chunk'
            ))

            chunk_start = chunk_end - CHUNK_OVERLAP
            if chunk_start >= total_lines - CHUNK_OVERLAP:
                break

        return chunks

    def _find_semantic_breaks(self, lines: list[str], language: str) -> list[int]:
        patterns = self.SEMANTIC_BREAKS.get(language, self.SEMANTIC_BREAKS['default'])
        breaks = []
        for i, line in enumerate(lines):
            for pattern in patterns:
                if re.match(pattern, line.strip()):
                    breaks.append(i)
                    break
        return breaks

    def _find_chunk_end(self, start: int, break_points: list[int], total: int) -> int:
        target = start + 400
        max_end = min(start + MAX_CHUNK_SIZE, total)
        valid = [bp for bp in break_points if start + 100 < bp <= max_end]
        if valid:
            return min(valid, key=lambda x: abs(x - target))
        return max_end
```

---

## 3. Agent Loop

```python
class HotspotAgent:
    """Long-running LLM agent that explores codebases."""

    def __init__(self, project_id: str, llm: LLM):
        self.project_id = project_id
        self.llm = llm
        self.tools = AgentTools(project_id)
        self.memory = AgentMemory(project_id)

    async def run(
        self,
        goal: str,
        max_iterations: int = 100,
        timeout_minutes: int = 120
    ) -> AgentResult:
        """
        Main agent loop.

        Example goals:
        - "Create high-level documentation of this codebase"
        - "Find patterns and rules for AI coding tools"
        """
        start_time = time.time()
        self.memory.set_goal(goal)

        for iteration in range(max_iterations):
            # Check timeout
            if (time.time() - start_time) / 60 > timeout_minutes:
                break

            # OBSERVE: Current state
            state = self._observe()

            # THINK: LLM decides next action
            action = await self._think(state)

            if action.type == "DONE":
                break

            # ACT: Execute tool
            result = await self._act(action)

            # LEARN: Update memory
            await self._learn(action, result)

            # Persist periodically
            if iteration % 10 == 0:
                await self.memory.save()

        # Final save
        await self.memory.save()
        return self._get_result()

    def _observe(self) -> AgentState:
        return AgentState(
            goal=self.memory.goal,
            iteration=self.memory.iteration,
            files_explored=len(self.memory.files_explored),
            understanding=self.memory.understanding,
            recent_actions=self.memory.get_recent_actions(5),
            queue=self.memory.queue
        )

    async def _think(self, state: AgentState) -> Action:
        prompt = PLANNING_PROMPT.format(
            goal=state.goal,
            iteration=state.iteration,
            files_explored=state.files_explored,
            understanding=json.dumps(state.understanding, indent=2),
            recent_actions=self._format_actions(state.recent_actions),
            queue=state.queue
        )

        response = await self.llm.generate(
            prompt,
            tools=self.tools.schemas
        )

        return self._parse_action(response)

    async def _act(self, action: Action) -> ToolResult:
        tool = getattr(self.tools, action.name)
        result = await tool(**action.params)
        self.memory.add_action(action, result)
        return result

    async def _learn(self, action: Action, result: ToolResult):
        prompt = LEARNING_PROMPT.format(
            goal=self.memory.goal,
            action=f"{action.name}({action.params})",
            result=str(result)[:2000],
            understanding=json.dumps(self.memory.understanding, indent=2)
        )

        insights = await self.llm.generate(prompt)
        parsed = json.loads(insights)

        if parsed.get('new_understanding'):
            self.memory.update_understanding(parsed['new_understanding'])

        if parsed.get('explore_next'):
            self.memory.add_to_queue(parsed['explore_next'])

        if parsed.get('rules'):
            for rule in parsed['rules']:
                await self.tools.save_rule(rule)

        if parsed.get('questions'):
            for q in parsed['questions']:
                await self.tools.save_question(q)
```

---

## 4. Agent Tools

```python
class AgentTools:
    """Tools for codebase exploration."""

    def __init__(self, project_id: str):
        self.project_id = project_id
        self.db = create_client(SUPABASE_URL, SUPABASE_KEY)
        self.embedder = OpenAI()

    # ═══════════════════════════════════════════════════════════════════════
    # SEARCH
    # ═══════════════════════════════════════════════════════════════════════

    async def semantic_search(self, query: str, limit: int = 10) -> list[dict]:
        """Search by meaning."""
        embedding = await self._embed(query)
        result = self.db.rpc('search_semantic', {
            'p_project_id': self.project_id,
            'query_embedding': embedding,
            'match_count': limit
        }).execute()
        return result.data

    async def keyword_search(self, query: str, limit: int = 10) -> list[dict]:
        """Search by keywords (BM25)."""
        result = self.db.rpc('search_keyword', {
            'p_project_id': self.project_id,
            'query': query,
            'match_count': limit
        }).execute()
        return result.data

    async def grep(self, pattern: str, file_pattern: str = '%') -> list[dict]:
        """Search by regex pattern."""
        result = self.db.rpc('search_grep', {
            'p_project_id': self.project_id,
            'pattern': pattern,
            'file_pattern': file_pattern
        }).execute()
        return result.data

    # ═══════════════════════════════════════════════════════════════════════
    # READ
    # ═══════════════════════════════════════════════════════════════════════

    async def read_file(self, file_path: str) -> dict:
        """Read file content."""
        result = self.db.table('code_chunks').select('*').eq(
            'project_id', self.project_id
        ).eq('file_path', file_path).order('line_start').execute()

        content = '\n'.join(c['content'] for c in result.data)
        return {'file_path': file_path, 'content': content}

    async def list_files(self, directory: str = None) -> list[str]:
        """List files in codebase."""
        query = self.db.table('code_chunks').select('file_path').eq(
            'project_id', self.project_id
        )
        if directory:
            query = query.like('file_path', f'{directory}%')

        result = query.execute()
        return list(set(r['file_path'] for r in result.data))

    async def get_file_tree(self, max_depth: int = 3) -> dict:
        """Get directory structure."""
        files = await self.list_files()
        tree = {}
        for path in files:
            parts = path.split('/')[:max_depth + 1]
            current = tree
            for part in parts[:-1]:
                current = current.setdefault(part, {})
            current[parts[-1]] = None
        return tree

    # ═══════════════════════════════════════════════════════════════════════
    # SAVE
    # ═══════════════════════════════════════════════════════════════════════

    async def save_rule(self, rule: dict) -> str:
        """Save discovered rule."""
        result = self.db.table('rules').insert({
            'project_id': self.project_id,
            'title': rule['title'],
            'rule_text': rule['text'],
            'confidence': rule.get('confidence', 0.5),
            'evidence': rule.get('evidence', []),
            'scope': rule.get('scope', 'global')
        }).execute()
        return result.data[0]['id']

    async def save_question(self, question: dict) -> str:
        """Save question for human review."""
        result = self.db.table('questions').insert({
            'project_id': self.project_id,
            'question': question['text'],
            'context': question.get('context'),
            'examples': question.get('examples', []),
            'priority': question.get('priority', 'medium')
        }).execute()
        return result.data[0]['id']

    # ═══════════════════════════════════════════════════════════════════════
    # HELPERS
    # ═══════════════════════════════════════════════════════════════════════

    async def _embed(self, text: str) -> list[float]:
        response = self.embedder.embeddings.create(
            model='text-embedding-3-small',
            input=text
        )
        return response.data[0].embedding

    @property
    def schemas(self) -> list[dict]:
        """Tool schemas for LLM."""
        return [
            {
                "name": "semantic_search",
                "description": "Search code by meaning/concepts",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer", "default": 10}
                    },
                    "required": ["query"]
                }
            },
            {
                "name": "keyword_search",
                "description": "Search code by exact keywords",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer", "default": 10}
                    },
                    "required": ["query"]
                }
            },
            {
                "name": "grep",
                "description": "Search code by regex pattern",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "file_pattern": {"type": "string", "default": "%"}
                    },
                    "required": ["pattern"]
                }
            },
            {
                "name": "read_file",
                "description": "Read file content",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string"}
                    },
                    "required": ["file_path"]
                }
            },
            {
                "name": "list_files",
                "description": "List files in directory",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "directory": {"type": "string"}
                    }
                }
            },
            {
                "name": "get_file_tree",
                "description": "Get directory structure",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "max_depth": {"type": "integer", "default": 3}
                    }
                }
            },
            {
                "name": "save_rule",
                "description": "Save a discovered coding rule",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "text": {"type": "string"},
                        "confidence": {"type": "number"},
                        "evidence": {"type": "array"},
                        "scope": {"type": "string"}
                    },
                    "required": ["title", "text"]
                }
            },
            {
                "name": "save_question",
                "description": "Save a question for human review",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "context": {"type": "string"},
                        "examples": {"type": "array"},
                        "priority": {"type": "string"}
                    },
                    "required": ["text"]
                }
            },
            {
                "name": "finish",
                "description": "Signal exploration is complete",
                "parameters": {"type": "object", "properties": {}}
            }
        ]
```

---

## 5. Agent Memory

```python
class AgentMemory:
    """Agent working memory with Supabase persistence."""

    def __init__(self, project_id: str):
        self.project_id = project_id
        self.db = create_client(SUPABASE_URL, SUPABASE_KEY)

        self.goal: str = None
        self.iteration: int = 0
        self.files_explored: set = set()
        self.understanding: dict = {}
        self.queue: list = []
        self.action_history: list = []

    def set_goal(self, goal: str):
        self.goal = goal
        self.understanding['goal'] = goal

    def update_understanding(self, new_info: dict):
        """Merge new understanding."""
        self._deep_merge(self.understanding, new_info)

    def add_action(self, action: Action, result: ToolResult):
        self.action_history.append({
            'iteration': self.iteration,
            'action': action.name,
            'params': action.params,
            'summary': str(result)[:500]
        })
        if action.name == 'read_file':
            self.files_explored.add(action.params['file_path'])
        self.iteration += 1

    def get_recent_actions(self, n: int) -> list:
        return self.action_history[-n:]

    def add_to_queue(self, items: list):
        for item in items:
            if item not in self.queue:
                self.queue.append(item)

    async def save(self):
        """Persist to Supabase."""
        self.db.table('agent_memory').upsert({
            'project_id': self.project_id,
            'goal': self.goal,
            'iteration': self.iteration,
            'files_explored': list(self.files_explored),
            'understanding': self.understanding,
            'exploration_queue': self.queue,
            'action_history': self.action_history[-50:],
            'updated_at': datetime.utcnow().isoformat()
        }).execute()

    async def load(self):
        """Load from Supabase (for resuming)."""
        result = self.db.table('agent_memory').select('*').eq(
            'project_id', self.project_id
        ).single().execute()

        if result.data:
            self.goal = result.data['goal']
            self.iteration = result.data['iteration']
            self.files_explored = set(result.data['files_explored'])
            self.understanding = result.data['understanding']
            self.queue = result.data['exploration_queue']
            self.action_history = result.data['action_history']

    def _deep_merge(self, base: dict, updates: dict):
        for key, value in updates.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._deep_merge(base[key], value)
            else:
                base[key] = value
```

---

## 6. LLM Prompts

### Planning Prompt

```python
PLANNING_PROMPT = """
You are an AI agent exploring a codebase.

GOAL: {goal}

CURRENT STATE:
- Iteration: {iteration}
- Files explored: {files_explored}
- Understanding so far:
{understanding}

RECENT ACTIONS:
{recent_actions}

EXPLORATION QUEUE:
{queue}

AVAILABLE TOOLS:
- semantic_search(query): Search by meaning
- keyword_search(query): Search by keywords
- grep(pattern): Search by regex
- read_file(file_path): Read a file
- list_files(directory): List files
- get_file_tree(): Get directory structure
- save_rule(title, text, confidence): Save a discovered rule
- save_question(text, context): Save question for human
- finish(): Complete exploration

INSTRUCTIONS:
1. Think about what you still need to understand
2. Consider what areas haven't been explored
3. If you find a pattern, save it as a rule
4. If something is unclear, save it as a question
5. When goal is achieved, call finish()

Respond with a single tool call.
"""
```

### Learning Prompt

```python
LEARNING_PROMPT = """
You explored a codebase and got this result.

GOAL: {goal}

ACTION: {action}

RESULT:
{result}

CURRENT UNDERSTANDING:
{understanding}

Based on this result, extract:
1. new_understanding: What did you learn? (dict to merge)
2. explore_next: What files/areas to explore next? (list)
3. rules: Any patterns worth saving? (list of {{title, text, confidence}})
4. questions: Anything unclear needing human input? (list of {{text, context}})

Respond in JSON only.
"""
```

---

## 7. MCP Server

```python
from mcp.server import Server

server = Server("hotspot-rules")

@server.tool()
async def get_rules(project_id: str, file_path: str = None) -> list[dict]:
    """Get rules for AI coding tools."""
    query = supabase.table('rules').select('*').eq(
        'project_id', project_id
    ).eq('status', 'confirmed')

    rules = query.execute().data

    if file_path:
        rules = [r for r in rules if matches_scope(r['scope'], file_path)]

    return rules

@server.tool()
async def get_context(project_id: str) -> dict:
    """Get codebase understanding."""
    result = supabase.table('agent_memory').select('understanding').eq(
        'project_id', project_id
    ).single().execute()

    return result.data['understanding'] if result.data else {}

@server.tool()
async def get_questions(project_id: str) -> list[dict]:
    """Get pending questions for human review."""
    return supabase.table('questions').select('*').eq(
        'project_id', project_id
    ).eq('status', 'pending').execute().data
```

---

## 8. Usage

```python
# Create agent
agent = HotspotAgent(
    project_id="abc-123",
    llm=Claude()
)

# Run documentation task
result = await agent.run(
    goal="Create high-level documentation of this codebase. "
         "Understand the architecture, key components, and how they interact."
)

# Run rule discovery task
result = await agent.run(
    goal="Find coding patterns and rules that AI tools should follow. "
         "Look for conventions, constraints, and common gotchas."
)
```

---

## Summary

| Component | Technology |
|-----------|------------|
| **Code storage** | Supabase (code_chunks) |
| **Vector search** | pgvector |
| **Keyword search** | PostgreSQL tsvector (BM25) |
| **Grep search** | PostgreSQL regex |
| **Rules/Questions** | Supabase tables |
| **Agent memory** | Supabase (persisted) |
| **LLM** | Claude / GPT-4 |
| **Delivery** | MCP Server |

Single database. Three search types. Long-running agent with persistent memory.
