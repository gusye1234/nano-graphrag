import json
import os
from dataclasses import dataclass

from .._utils import logger
from ..base import BaseKVStorage


@dataclass
class PostgresKVStorage(BaseKVStorage):
    """KV storage backed by a Postgres database, e.g. a Floo managed Postgres.

    Modeled on ``JsonKVStorage`` (same ``BaseKVStorage`` interface) and on
    ``Neo4jStorage`` for configuration: the connection string is read from
    ``addon_params`` in the global config, under ``floo_postgres_url`` (or
    ``postgres_url``), falling back to the ``FLOO_POSTGRES_URL`` or
    ``DATABASE_URL`` environment variables. Floo provisions the database and
    hands out this connection string for the app; see
    ``docs/use_floo_postgres_for_graphrag.md``.

    Values are stored as JSONB in a single table, one row per
    (namespace, id), so every KV namespace GraphRAG creates (full_docs,
    text_chunks, llm_response_cache, community_reports) can share one
    Floo Postgres database.
    """

    def __post_init__(self):
        addon_params = self.global_config.get("addon_params", {}) or {}
        self.postgres_url = (
            addon_params.get("floo_postgres_url")
            or addon_params.get("postgres_url")
            or os.environ.get("FLOO_POSTGRES_URL")
            or os.environ.get("DATABASE_URL")
        )
        if self.postgres_url is None:
            raise ValueError(
                "Missing floo_postgres_url in addon_params (or the "
                "FLOO_POSTGRES_URL / DATABASE_URL environment variable): "
                "PostgresKVStorage needs a Postgres connection string, "
                "e.g. the one for a Floo managed Postgres database"
            )
        self._pool = None
        logger.info(f"Using Postgres KV storage for namespace {self.namespace}")

    async def _get_pool(self):
        if self._pool is None:
            try:
                import asyncpg
            except ImportError as e:
                raise ImportError(
                    "PostgresKVStorage requires the asyncpg package: "
                    "pip install asyncpg"
                ) from e
            self._pool = await asyncpg.create_pool(self.postgres_url)
            async with self._pool.acquire() as conn:
                await conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS nano_graphrag_kv (
                        namespace TEXT NOT NULL,
                        id TEXT NOT NULL,
                        value JSONB NOT NULL,
                        PRIMARY KEY (namespace, id)
                    )
                    """
                )
        return self._pool

    async def index_start_callback(self):
        await self._get_pool()

    async def all_keys(self) -> list[str]:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT id FROM nano_graphrag_kv WHERE namespace = $1",
                self.namespace,
            )
        return [row["id"] for row in rows]

    async def get_by_id(self, id):
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT value FROM nano_graphrag_kv "
                "WHERE namespace = $1 AND id = $2",
                self.namespace,
                id,
            )
        if row is None:
            return None
        value = row["value"]
        return json.loads(value) if isinstance(value, str) else value

    async def get_by_ids(self, ids, fields=None):
        if not ids:
            return []
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT id, value FROM nano_graphrag_kv "
                "WHERE namespace = $1 AND id = ANY($2::text[])",
                self.namespace,
                list(ids),
            )
        by_id = {}
        for row in rows:
            value = row["value"]
            by_id[row["id"]] = json.loads(value) if isinstance(value, str) else value
        if fields is None:
            return [by_id.get(id, None) for id in ids]
        return [
            (
                {k: v for k, v in by_id[id].items() if k in fields}
                if by_id.get(id, None)
                else None
            )
            for id in ids
        ]

    async def filter_keys(self, data: list[str]) -> set[str]:
        if not data:
            return set()
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT id FROM nano_graphrag_kv "
                "WHERE namespace = $1 AND id = ANY($2::text[])",
                self.namespace,
                list(data),
            )
        existing = {row["id"] for row in rows}
        return set([s for s in data if s not in existing])

    async def upsert(self, data: dict[str, dict]):
        if not data:
            return
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            await conn.executemany(
                "INSERT INTO nano_graphrag_kv (namespace, id, value) "
                "VALUES ($1, $2, $3::jsonb) "
                "ON CONFLICT (namespace, id) DO UPDATE SET value = EXCLUDED.value",
                [
                    (self.namespace, id, json.dumps(value))
                    for id, value in data.items()
                ],
            )

    async def drop(self):
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                "DELETE FROM nano_graphrag_kv WHERE namespace = $1",
                self.namespace,
            )
