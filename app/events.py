"""SQLite log of recognition events (sightings of known people and unknowns)."""
from __future__ import annotations

import csv
import io
import sqlite3
import threading
from datetime import datetime
from pathlib import Path


class EventLog:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute(
                """CREATE TABLE IF NOT EXISTS events (
                       id INTEGER PRIMARY KEY AUTOINCREMENT,
                       ts TEXT NOT NULL,
                       name TEXT NOT NULL,
                       similarity REAL,
                       snapshot TEXT
                   )"""
            )
            self._conn.commit()

    def log(self, name: str, similarity: float | None = None, snapshot: str | None = None) -> None:
        ts = datetime.now().isoformat(timespec="seconds")
        with self._lock:
            self._conn.execute(
                "INSERT INTO events (ts, name, similarity, snapshot) VALUES (?, ?, ?, ?)",
                (ts, name, similarity, snapshot),
            )
            self._conn.commit()

    def recent(self, limit: int = 200) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT ts, name, similarity, snapshot FROM events ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {"ts": ts, "name": name, "similarity": sim, "snapshot": snap}
            for ts, name, sim, snap in rows
        ]

    def export_csv(self) -> str:
        with self._lock:
            rows = self._conn.execute(
                "SELECT ts, name, similarity, snapshot FROM events ORDER BY id"
            ).fetchall()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["timestamp", "name", "similarity", "snapshot"])
        writer.writerows(rows)
        return buf.getvalue()
