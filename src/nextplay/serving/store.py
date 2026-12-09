"""Where a user's recent events live (Redis) and where every event is logged (Postgres), with in-memory versions
for tests and for running without either."""

from __future__ import annotations

from collections import defaultdict
from typing import Protocol

HISTORY_LENGTH = 50


class HistoryStore(Protocol):
    def append(self, user: str, item: int, ts: int) -> None: ...

    def recent(self, user: str) -> list[tuple[int, int]]:
        """(item, ts) pairs, oldest first, at most HISTORY_LENGTH."""


class EventLog(Protocol):
    def record(self, user: str, item: int, ts: int) -> None: ...

    def count(self) -> int: ...


class MemoryStore:
    def __init__(self) -> None:
        self.data: dict[str, list[tuple[int, int]]] = defaultdict(list)

    def append(self, user: str, item: int, ts: int) -> None:
        self.data[user] = [*self.data[user], (item, ts)][-HISTORY_LENGTH:]

    def recent(self, user: str) -> list[tuple[int, int]]:
        return list(self.data.get(user, []))


class RedisStore:
    """One capped list per user, entries "item:ts", newest at the right."""

    def __init__(self, client: object) -> None:
        self.client = client

    def append(self, user: str, item: int, ts: int) -> None:
        key = f"nextplay:history:{user}"
        pipe = self.client.pipeline()  # type: ignore[attr-defined]
        pipe.rpush(key, f"{item}:{ts}")
        pipe.ltrim(key, -HISTORY_LENGTH, -1)
        pipe.execute()

    def recent(self, user: str) -> list[tuple[int, int]]:
        raw = self.client.lrange(f"nextplay:history:{user}", 0, -1)  # type: ignore[attr-defined]
        pairs = (r.decode() if isinstance(r, bytes) else r for r in raw)
        return [(int(a), int(b)) for a, b in (p.split(":") for p in pairs)]


class MemoryLog:
    def __init__(self) -> None:
        self.rows: list[tuple[str, int, int]] = []

    def record(self, user: str, item: int, ts: int) -> None:
        self.rows.append((user, item, ts))

    def count(self) -> int:
        return len(self.rows)


class PostgresLog:
    def __init__(self, url: str) -> None:
        import psycopg

        self.conn = psycopg.connect(url, autocommit=True)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS events (user_id text NOT NULL, item int NOT NULL, ts bigint NOT NULL)"
        )

    def record(self, user: str, item: int, ts: int) -> None:
        self.conn.execute("INSERT INTO events (user_id, item, ts) VALUES (%s, %s, %s)", (user, item, ts))

    def count(self) -> int:
        row = self.conn.execute("SELECT count(*) FROM events").fetchone()
        return int(row[0]) if row else 0
