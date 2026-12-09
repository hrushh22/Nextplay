"""The item catalogue used for display: item id -> title. Postgres in the compose and Kubernetes stacks, SQLite for a
single-container demo (the Hugging Face Space), a dict for tests."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Protocol


class Catalog(Protocol):
    def titles(self, items: Sequence[int]) -> dict[int, str]:
        """Titles of the items that are in the catalogue."""

    def load(self, rows: Iterable[tuple[int, str]]) -> None:
        """Insert or replace (item, title) rows."""

    def count(self) -> int: ...


class MemoryCatalog:
    def __init__(self, rows: Iterable[tuple[int, str]] = ()) -> None:
        self.data: dict[int, str] = dict(rows)

    def titles(self, items: Sequence[int]) -> dict[int, str]:
        return {i: self.data[i] for i in items if i in self.data}

    def load(self, rows: Iterable[tuple[int, str]]) -> None:
        self.data.update(rows)

    def count(self) -> int:
        return len(self.data)


class SqliteCatalog:
    """A file (or ":memory:") with one table. One connection shared by the request threads, guarded by a lock."""

    def __init__(self, path: str | Path) -> None:
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock, self.conn:
            self.conn.execute("CREATE TABLE IF NOT EXISTS items (item INTEGER PRIMARY KEY, title TEXT NOT NULL)")

    def titles(self, items: Sequence[int]) -> dict[int, str]:
        if not items:
            return {}
        marks = ",".join("?" * len(items))
        with self.lock:
            rows = self.conn.execute(f"SELECT item, title FROM items WHERE item IN ({marks})", list(items)).fetchall()
        return {int(i): str(t) for i, t in rows}

    def load(self, rows: Iterable[tuple[int, str]]) -> None:
        with self.lock, self.conn:
            self.conn.executemany("INSERT OR REPLACE INTO items (item, title) VALUES (?, ?)", rows)

    def count(self) -> int:
        with self.lock:
            return int(self.conn.execute("SELECT count(*) FROM items").fetchone()[0])


class PostgresCatalog:
    def __init__(self, url: str) -> None:
        import psycopg

        self.conn = psycopg.connect(url, autocommit=True)
        self.conn.execute("CREATE TABLE IF NOT EXISTS items (item int PRIMARY KEY, title text NOT NULL)")

    def titles(self, items: Sequence[int]) -> dict[int, str]:
        rows = self.conn.execute("SELECT item, title FROM items WHERE item = ANY(%s)", (list(items),)).fetchall()
        return {int(i): str(t) for i, t in rows}

    def load(self, rows: Iterable[tuple[int, str]]) -> None:
        with self.conn.transaction(), self.conn.cursor() as cur:
            cur.execute("CREATE TEMP TABLE stage (item int, title text) ON COMMIT DROP")
            with cur.copy("COPY stage (item, title) FROM STDIN") as copy:
                for row in rows:
                    copy.write_row(row)
            cur.execute(
                "INSERT INTO items SELECT item, title FROM stage "
                "ON CONFLICT (item) DO UPDATE SET title = EXCLUDED.title"
            )

    def count(self) -> int:
        row = self.conn.execute("SELECT count(*) FROM items").fetchone()
        return int(row[0]) if row else 0


TITLES_FILE = "titles.tsv"


def write_titles(path: Path, titles: Sequence[str]) -> None:
    """One line per item, in item order: the item id, a tab, the title (tabs and newlines in titles become spaces)."""
    with path.open("w", encoding="utf-8") as f:
        for i, title in enumerate(titles):
            f.write(f"{i}\t{' '.join(title.split())}\n")


def read_titles(path: Path) -> Iterable[tuple[int, str]]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            item, _, title = line.rstrip("\n").partition("\t")
            yield int(item), title


def synthetic_titles(items: int) -> Iterable[tuple[int, str]]:
    return ((i, f"Item {i}") for i in range(items))
