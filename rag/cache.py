import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import redis


class AnswerCache:
    def __init__(
        self,
        redis_url: str,
        sqlite_path: Path,
        ttl_seconds: int,
    ) -> None:
        self.ttl_seconds = ttl_seconds
        self.redis_client: redis.Redis | None = None
        self.sqlite_path = sqlite_path

        self._init_sqlite()
        if redis_url:
            self.redis_client = redis.from_url(redis_url, decode_responses=True)

    def make_key(self, question: str, document_id: str | None, top_k: int) -> str:
        normalized = " ".join(question.lower().split())
        payload = json.dumps(
            {"question": normalized, "document_id": document_id, "top_k": top_k},
            sort_keys=True,
        )
        return "rag:answer:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        if self.redis_client:
            try:
                value = self.redis_client.get(key)
                return json.loads(value) if value else None
            except redis.RedisError:
                return self._get_sqlite(key)

        return self._get_sqlite(key)

    def set(self, key: str, value: dict[str, Any]) -> None:
        serialized = json.dumps(value)
        if self.redis_client:
            try:
                self.redis_client.setex(key, self.ttl_seconds, serialized)
                return
            except redis.RedisError:
                pass

        self._set_sqlite(key, serialized)

    def _get_sqlite(self, key: str) -> dict[str, Any] | None:
        with sqlite3.connect(self.sqlite_path) as connection:
            row = connection.execute(
                "SELECT value, expires_at FROM answer_cache WHERE key = ?",
                (key,),
            ).fetchone()
            if not row:
                return None

            value, expires_at = row
            if expires_at <= time.time():
                connection.execute("DELETE FROM answer_cache WHERE key = ?", (key,))
                return None

            return json.loads(value)

    def _set_sqlite(self, key: str, serialized: str) -> None:
        expires_at = int(time.time() + self.ttl_seconds)
        with sqlite3.connect(self.sqlite_path) as connection:
            connection.execute(
                """
                INSERT INTO answer_cache (key, value, expires_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    expires_at = excluded.expires_at
                """,
                (key, serialized, expires_at),
            )

    def _init_sqlite(self) -> None:
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.sqlite_path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS answer_cache (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    expires_at INTEGER NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_answer_cache_expires_at ON answer_cache(expires_at)"
            )
