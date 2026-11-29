"""Base SQLite du service de maintenance de démonstration (historique, tickets, idempotence)."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from ..config import PROJECT_ROOT

SEED_FILE = PROJECT_ROOT / "data" / "mcp_seed.json"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS equipment (equipment_id TEXT PRIMARY KEY, label TEXT, site TEXT);
CREATE TABLE IF NOT EXISTS tickets (
  ticket_id TEXT PRIMARY KEY, equipment_id TEXT NOT NULL, date TEXT, type TEXT, title TEXT,
  description TEXT, status TEXT, priority TEXT DEFAULT 'normale', created_by TEXT,
  idempotency_key TEXT UNIQUE, approval_nonce TEXT UNIQUE, created_at TEXT
);
CREATE TABLE IF NOT EXISTS audit (at TEXT, username TEXT, tool TEXT, equipment_id TEXT, outcome TEXT);
"""


class MaintenanceStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        with self._connect() as conn:
            conn.executescript(_SCHEMA)
            if conn.execute("SELECT COUNT(*) FROM equipment").fetchone()[0] == 0 and SEED_FILE.exists():
                self._seed(conn, json.loads(SEED_FILE.read_text(encoding="utf-8")))

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _seed(conn: sqlite3.Connection, seed: dict[str, Any]) -> None:
        conn.executemany("INSERT INTO equipment VALUES (:equipment_id, :label, :site)", seed["equipment"])
        conn.executemany(
            "INSERT INTO tickets (ticket_id, equipment_id, date, type, title, description, status, created_by)"
            " VALUES (:ticket_id, :equipment_id, :date, :type, :title, :description, :status, 'import')",
            seed["tickets"])

    def equipment_exists(self, equipment_id: str) -> bool:
        with self._connect() as conn:
            return conn.execute("SELECT 1 FROM equipment WHERE equipment_id=?", (equipment_id,)).fetchone() is not None

    def history(self, equipment_id: str, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT ticket_id, date, type, title, description, status FROM tickets WHERE equipment_id=?"
                " ORDER BY date DESC, ticket_id DESC LIMIT ?", (equipment_id, limit)).fetchall()
        return [dict(r) for r in rows]

    def open_tickets(self, equipment_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT ticket_id, date, type, title, description, status FROM tickets"
                " WHERE equipment_id=? AND status='Ouvert' ORDER BY date DESC", (equipment_id,)).fetchall()
        return [dict(r) for r in rows]

    def by_idempotency_key(self, key: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM tickets WHERE idempotency_key=?", (key,)).fetchone()
        return dict(row) if row else None

    def nonce_used(self, nonce: str) -> bool:
        with self._connect() as conn:
            return conn.execute("SELECT 1 FROM tickets WHERE approval_nonce=?", (nonce,)).fetchone() is not None

    def create_ticket(self, equipment_id: str, title: str, description: str, priority: str, username: str,
                      idempotency_key: str, nonce: str) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            existing = conn.execute("SELECT * FROM tickets WHERE idempotency_key=?", (idempotency_key,)).fetchone()
            if existing:
                return {**dict(existing), "duplicate": True}
            number = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] + 9000
            ticket = {
                "ticket_id": f"T-{number}", "equipment_id": equipment_id, "date": date.today().isoformat(),
                "type": "Corrective", "title": title, "description": description, "status": "Ouvert",
                "priority": priority, "created_by": username, "idempotency_key": idempotency_key,
                "approval_nonce": nonce, "created_at": datetime.now(UTC).isoformat(),
            }
            conn.execute(
                "INSERT INTO tickets VALUES (:ticket_id, :equipment_id, :date, :type, :title, :description, :status,"
                " :priority, :created_by, :idempotency_key, :approval_nonce, :created_at)", ticket)
            return {**ticket, "duplicate": False}

    def audit(self, username: str, tool: str, equipment_id: str, outcome: str) -> None:
        with self._connect() as conn:
            conn.execute("INSERT INTO audit VALUES (?, ?, ?, ?, ?)",
                         (datetime.now(UTC).isoformat(), username, tool, equipment_id, outcome))

    def audit_log(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM audit ORDER BY at").fetchall()]
