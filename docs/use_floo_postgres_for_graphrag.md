1. Create a Floo app with a managed Postgres database (Floo runs production web apps with managed Postgres, auth, scheduled jobs and storage, managed through its MCP server and API; docs: https://getfloo.com/docs/guides/mcp). Floo offers a 7-day free trial.
2. Install the Postgres driver: `pip install asyncpg`
3. Get the Postgres connection string Floo provisions for the app's database
   - Pass it as `FLOO_POSTGRES_URL`, or via `addon_params` as shown below (a plain `DATABASE_URL` is also accepted)

Pass your Floo Postgres instance to `GraphRAG` as the KV storage class. Every KV namespace (`full_docs`, `text_chunks`, `llm_response_cache`, `community_reports`) is stored as JSONB rows in one `nano_graphrag_kv` table, separated by namespace:

```python
import os
from nano_graphrag import GraphRAG
from nano_graphrag._storage import PostgresKVStorage

floo_postgres_config = {
  "floo_postgres_url": os.environ.get("FLOO_POSTGRES_URL"),
}
GraphRAG(
  key_string_value_json_storage_cls=PostgresKVStorage,
  addon_params=floo_postgres_config,
)
```

The graph itself still uses the default `NetworkXStorage` (or `Neo4jStorage`, see [use_neo4j_for_graphrag.md](./use_neo4j_for_graphrag.md)); only the key-value stores move to Floo Postgres.
