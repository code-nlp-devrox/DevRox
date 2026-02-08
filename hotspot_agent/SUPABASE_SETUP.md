# Supabase Setup Guide

Step-by-step guide to set up Supabase for the Hotspot Agent.

---

## 1. Create Supabase Project

1. Go to [supabase.com](https://supabase.com)
2. Sign up / Log in
3. Click **New Project**
4. Fill in:
   - **Name:** `hotspot-agent` (or your choice)
   - **Database Password:** Generate a strong password (save it!)
   - **Region:** Choose closest to your users
   - **Plan:** Free tier works for development
5. Click **Create new project**
6. Wait ~2 minutes for provisioning

---

## 2. Get Your Credentials

Once project is ready, go to **Project Settings** → **API**

Save these values:

```env
SUPABASE_URL=https://xxxxxxxxxxxxx.supabase.co
SUPABASE_ANON_KEY=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
SUPABASE_SERVICE_KEY=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
```

| Key | Use |
|-----|-----|
| `SUPABASE_URL` | API endpoint |
| `SUPABASE_ANON_KEY` | Client-side (limited permissions) |
| `SUPABASE_SERVICE_KEY` | Server-side (full access) - keep secret! |

**For the agent, use `SUPABASE_SERVICE_KEY`** (server-side only).

---

## 3. Enable Vector Extension

Go to **SQL Editor** and run:

```sql
-- Enable pgvector for embeddings
CREATE EXTENSION IF NOT EXISTS vector;
```

Verify it's enabled:

```sql
SELECT * FROM pg_extension WHERE extname = 'vector';
```

---

## 4. Create Tables

Run these in **SQL Editor**:

### Projects Table

```sql
CREATE TABLE projects (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    -- Owner
    user_id TEXT NOT NULL,

    -- Repository info
    repo_owner TEXT NOT NULL,
    repo_name TEXT NOT NULL,
    branch TEXT DEFAULT 'main',

    -- Status
    status TEXT DEFAULT 'pending',  -- 'pending' | 'indexing' | 'exploring' | 'complete' | 'error'
    error_message TEXT,

    -- Stats
    total_files INT DEFAULT 0,
    total_chunks INT DEFAULT 0,

    -- Timestamps
    created_at TIMESTAMP DEFAULT NOW(),
    updated_at TIMESTAMP DEFAULT NOW(),

    UNIQUE(user_id, repo_owner, repo_name, branch)
);

CREATE INDEX idx_projects_user ON projects(user_id);
CREATE INDEX idx_projects_status ON projects(status);
```

### Code Chunks Table

```sql
CREATE TABLE code_chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project_id UUID NOT NULL REFERENCES projects(id) ON DELETE CASCADE,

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

    -- Keyword search (BM25) - auto-generated
    search_tokens TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('english', content)
    ) STORED,

    -- Metadata
    created_at TIMESTAMP DEFAULT NOW(),

    UNIQUE(project_id, file_path, line_start)
);

-- Vector index (HNSW - better performance than ivfflat)
CREATE INDEX idx_chunks_embedding ON code_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Full-text search index
CREATE INDEX idx_chunks_search ON code_chunks
    USING gin(search_tokens);

-- Lookup indexes
CREATE INDEX idx_chunks_project ON code_chunks(project_id);
CREATE INDEX idx_chunks_file ON code_chunks(project_id, file_path);
```

### Rules Table

```sql
CREATE TABLE rules (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project_id UUID NOT NULL REFERENCES projects(id) ON DELETE CASCADE,

    -- Content
    title TEXT NOT NULL,
    rule_text TEXT NOT NULL,

    -- Confidence & status
    confidence FLOAT NOT NULL DEFAULT 0.5,
    status TEXT NOT NULL DEFAULT 'draft',  -- 'draft' | 'pending_review' | 'confirmed' | 'rejected'

    -- Evidence
    evidence JSONB DEFAULT '[]',  -- [{file_path, line_start, line_end, snippet}]
    scope TEXT DEFAULT 'global',  -- 'global' | 'src/api/**' | etc.

    -- Metadata
    category TEXT,  -- 'architecture' | 'security' | 'style' | 'testing' | etc.
    created_at TIMESTAMP DEFAULT NOW(),
    updated_at TIMESTAMP DEFAULT NOW()
);

CREATE INDEX idx_rules_project ON rules(project_id);
CREATE INDEX idx_rules_status ON rules(project_id, status);
```

### Questions Table

```sql
CREATE TABLE questions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project_id UUID NOT NULL REFERENCES projects(id) ON DELETE CASCADE,

    -- Content
    question TEXT NOT NULL,
    context TEXT,
    examples JSONB DEFAULT '[]',  -- [{file_path, line_start, line_end, snippet}]

    -- Status
    status TEXT DEFAULT 'pending',  -- 'pending' | 'answered' | 'dismissed'
    answer TEXT,
    priority TEXT DEFAULT 'medium',  -- 'low' | 'medium' | 'high'

    -- Metadata
    answered_by TEXT,
    created_at TIMESTAMP DEFAULT NOW(),
    answered_at TIMESTAMP
);

CREATE INDEX idx_questions_project ON questions(project_id);
CREATE INDEX idx_questions_status ON questions(project_id, status);
```

### Agent Memory Table

```sql
CREATE TABLE agent_memory (
    project_id UUID PRIMARY KEY REFERENCES projects(id) ON DELETE CASCADE,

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

---

## 5. Create Search Functions

### Semantic Search (Vector)

```sql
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
    language TEXT,
    similarity FLOAT
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        c.id,
        c.file_path,
        c.content,
        c.line_start,
        c.line_end,
        c.language,
        1 - (c.embedding <=> query_embedding) AS similarity
    FROM code_chunks c
    WHERE c.project_id = p_project_id
      AND c.embedding IS NOT NULL
    ORDER BY c.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;
```

### Keyword Search (BM25)

```sql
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
    language TEXT,
    rank FLOAT
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        c.id,
        c.file_path,
        c.content,
        c.line_start,
        c.line_end,
        c.language,
        ts_rank(c.search_tokens, websearch_to_tsquery('english', query)) AS rank
    FROM code_chunks c
    WHERE c.project_id = p_project_id
      AND c.search_tokens @@ websearch_to_tsquery('english', query)
    ORDER BY rank DESC
    LIMIT match_count;
END;
$$;
```

### Grep Search (Regex)

```sql
  CREATE OR REPLACE FUNCTION search_grep(                                                    
      p_project_id UUID,                                                                     
      pattern TEXT,                                                                          
      file_pattern TEXT DEFAULT '%',                                                         
      match_count INT DEFAULT 50,                                                            
      p_offset INT DEFAULT 0                                                                 
  )                                                                                          
  RETURNS TABLE (                                                                            
      id UUID,                                                                               
      file_path TEXT,                                                                        
      content TEXT,                                                                          
      line_start INT,                                                                        
      line_end INT,                                                                          
      language TEXT                                                                          
  )                                                                                          
  LANGUAGE plpgsql                                                                           
  SECURITY DEFINER  -- or INVOKER depending on your RLS strategy                             
  AS $$                                                                                      
  BEGIN                                                                                      
      -- Basic validation                                                                    
      IF pattern IS NULL OR pattern = '' THEN                                                
          RAISE EXCEPTION 'Pattern cannot be empty';                                         
      END IF;                                                                                
                                                                                             
      RETURN QUERY                                                                           
      SELECT                                                                                 
          c.id,                                                                              
          c.file_path,                                                                       
          c.content,                                                                         
          c.line_start,                                                                      
          c.line_end,                                                                        
          c.language                                                                         
      FROM code_chunks c                                                                     
      WHERE c.project_id = p_project_id                                                      
        AND c.file_path LIKE file_pattern                                                    
        AND c.content ~* pattern                                                             
      ORDER BY c.file_path, c.line_start                                                     
      LIMIT match_count                                                                      
      OFFSET p_offset;                                                                       
  END;                                                                                       
  $$;                                                                                        
```

### List Files

```sql
CREATE OR REPLACE FUNCTION list_project_files(
    p_project_id UUID,
    directory_prefix TEXT DEFAULT NULL
)
RETURNS TABLE (
    file_path TEXT,
    language TEXT,
    chunk_count BIGINT
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        c.file_path,
        c.language,
        COUNT(*) AS chunk_count
    FROM code_chunks c
    WHERE c.project_id = p_project_id
      AND (directory_prefix IS NULL OR c.file_path LIKE directory_prefix || '%')
    GROUP BY c.file_path, c.language
    ORDER BY c.file_path;
END;
$$;
```

---

## 6. Set Up Row Level Security (Optional but Recommended)

Enable RLS for multi-tenant security:

```sql
-- Enable RLS on all tables
ALTER TABLE projects ENABLE ROW LEVEL SECURITY;
ALTER TABLE code_chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE rules ENABLE ROW LEVEL SECURITY;
ALTER TABLE questions ENABLE ROW LEVEL SECURITY;
ALTER TABLE agent_memory ENABLE ROW LEVEL SECURITY;

-- Projects: Users can only see their own projects
CREATE POLICY "Users can view own projects"
    ON projects FOR SELECT
    USING (auth.uid()::text = user_id);

CREATE POLICY "Users can insert own projects"
    ON projects FOR INSERT
    WITH CHECK (auth.uid()::text = user_id);

CREATE POLICY "Users can update own projects"
    ON projects FOR UPDATE
    USING (auth.uid()::text = user_id);

CREATE POLICY "Users can delete own projects"
    ON projects FOR DELETE
    USING (auth.uid()::text = user_id);

-- Code chunks: Access through project ownership
CREATE POLICY "Users can view own code chunks"
    ON code_chunks FOR SELECT
    USING (
        EXISTS (
            SELECT 1 FROM projects
            WHERE projects.id = code_chunks.project_id
            AND projects.user_id = auth.uid()::text
        )
    );

-- Similar policies for rules, questions, agent_memory...

-- Service role bypasses RLS (for backend operations)
-- The SUPABASE_SERVICE_KEY automatically bypasses RLS
```

**Note:** If using service key for all operations (backend only), you can skip RLS setup.

---

## 7. Verify Setup

Run these queries to verify everything is working:

```sql
-- Check extensions
SELECT * FROM pg_extension WHERE extname = 'vector';

-- Check tables exist
SELECT table_name FROM information_schema.tables
WHERE table_schema = 'public';

-- Check functions exist
SELECT routine_name FROM information_schema.routines
WHERE routine_schema = 'public' AND routine_type = 'FUNCTION';

-- Check indexes
SELECT indexname, indexdef FROM pg_indexes
WHERE schemaname = 'public';
```

---

## 8. Test with Sample Data

Insert a test project and chunk:

```sql
-- Create test project
INSERT INTO projects (id, user_id, repo_owner, repo_name, status)
VALUES (
    'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11',
    'test-user',
    'test-owner',
    'test-repo',
    'complete'
);

-- Create test chunk (without embedding for now)
INSERT INTO code_chunks (project_id, file_path, content, line_start, line_end, language, chunk_type)
VALUES (
    'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11',
    'src/auth.py',
    'def authenticate_user(username, password):
    """Authenticate a user with username and password."""
    user = get_user_by_username(username)
    if user and verify_password(password, user.hashed_password):
        return create_access_token(user)
    return None',
    1,
    7,
    'python',
    'whole_file'
);

-- Test keyword search
SELECT * FROM search_keyword(
    'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11',
    'authenticate password'
);

-- Test grep
SELECT * FROM search_grep(
    'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11',
    'def \w+\('
);

-- Cleanup test data
DELETE FROM projects WHERE id = 'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11';
```

---

## 9. Python Client Setup

Install the Supabase Python client:

```bash
pip install supabase
```

Basic usage:

```python
from supabase import create_client
import os

# Initialize client
supabase = create_client(
    os.environ['SUPABASE_URL'],
    os.environ['SUPABASE_SERVICE_KEY']
)

# Insert a chunk
supabase.table('code_chunks').insert({
    'project_id': project_id,
    'file_path': 'src/main.py',
    'content': content,
    'line_start': 1,
    'line_end': 50,
    'language': 'python',
    'chunk_type': 'whole_file',
    'embedding': embedding  # list of 1536 floats
}).execute()

# Semantic search
results = supabase.rpc('search_semantic', {
    'p_project_id': project_id,
    'query_embedding': query_embedding,
    'match_count': 10
}).execute()

# Keyword search
results = supabase.rpc('search_keyword', {
    'p_project_id': project_id,
    'query': 'authenticate user',
    'match_count': 10
}).execute()

# Grep search
results = supabase.rpc('search_grep', {
    'p_project_id': project_id,
    'pattern': 'async def \\w+',
    'file_pattern': '%'
}).execute()
```

---

## 10. Environment Variables

Create a `.env` file:

```env
# Supabase
SUPABASE_URL=https://xxxxxxxxxxxxx.supabase.co
SUPABASE_SERVICE_KEY=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...

# OpenAI (for embeddings)
OPENAI_API_KEY=sk-...

# Optional: Anthropic (for agent LLM)
ANTHROPIC_API_KEY=sk-ant-...
```

---

## Quick Reference

### Tables

| Table | Purpose |
|-------|---------|
| `projects` | Repository metadata and status |
| `code_chunks` | Indexed code with embeddings |
| `rules` | Discovered coding rules |
| `questions` | Questions for human review |
| `agent_memory` | Agent state (resumable) |

### Functions

| Function | Purpose |
|----------|---------|
| `search_semantic(project_id, embedding, limit)` | Vector similarity search |
| `search_keyword(project_id, query, limit)` | BM25 full-text search |
| `search_grep(project_id, pattern, file_pattern, limit)` | Regex search |
| `list_project_files(project_id, directory)` | List files in project |

### Indexes

| Index | Type | Purpose |
|-------|------|---------|
| `idx_chunks_embedding` | HNSW | Fast vector search |
| `idx_chunks_search` | GIN | Fast full-text search |
| `idx_chunks_project` | B-tree | Filter by project |
| `idx_chunks_file` | B-tree | Filter by file path |

---

## Troubleshooting

### "function search_semantic does not exist"

Make sure you ran the function creation SQL. Check with:

```sql
SELECT routine_name FROM information_schema.routines
WHERE routine_schema = 'public';
```

### "column embedding does not exist" or vector errors

Make sure pgvector extension is enabled:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

### Slow vector search

Check that HNSW index exists and tune search:

```sql
-- Check index exists
SELECT indexname FROM pg_indexes WHERE indexname = 'idx_chunks_embedding';

-- Tune search quality vs speed (higher = better quality, slower)
SET hnsw.ef_search = 40;
```

### Full-text search returning no results

Check that content has search_tokens:

```sql
SELECT file_path, search_tokens FROM code_chunks LIMIT 5;
```

If `search_tokens` is NULL, the GENERATED column might not have been created properly. Recreate the table.

---

## Next Steps

1. ✅ Supabase project created
2. ✅ Extensions enabled (pgvector)
3. ✅ Tables created
4. ✅ Search functions created
5. ✅ Indexes created
6. ⬜ Build the indexer (chunk code, create embeddings, store)
7. ⬜ Build the agent (exploration loop)
8. ⬜ Build MCP server (serve rules to AI tools)
