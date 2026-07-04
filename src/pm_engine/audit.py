"""Git-backed Markdown audit log.

Every model mutation or evidence injection is written as a timestamped
Markdown document and committed to a dedicated local git repository —
an append-only, diff-able, cryptographically chained (git DAG) audit trail.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from git import Repo


class AuditLog:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            self.repo = Repo(self.root)
        except Exception:
            self.repo = Repo.init(self.root)
            with self.repo.config_writer() as cw:
                cw.set_value("user", "name", "pm-engine-audit")
                cw.set_value("user", "email", "audit@pm-engine.local")

    def record(self, event_type: str, payload: dict[str, Any], detail: str = "") -> str:
        """Write one Markdown audit entry and commit it. Returns commit sha."""
        stamp = datetime.now(timezone.utc)
        fname = f"{stamp.strftime('%Y%m%dT%H%M%S%f')}_{event_type}.md"
        path = self.root / fname
        body = (
            f"# Audit event: {event_type}\n\n"
            f"- **timestamp (UTC):** {stamp.isoformat()}\n"
            f"- **event type:** {event_type}\n\n"
            + (f"{detail}\n\n" if detail else "")
            + "## Payload\n\n```json\n"
            + json.dumps(payload, indent=2, default=str)
            + "\n```\n"
        )
        path.write_text(body, encoding="utf-8")
        self.repo.index.add([fname])
        commit = self.repo.index.commit(f"audit: {event_type} @ {stamp.isoformat()}")
        return commit.hexsha

    @contextmanager
    def mutation(self, event_type: str, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """Run a mutating operation and commit its outcome (or its failure).

        The yielded dict can be enriched with results; it is committed on exit.
        """
        record: dict[str, Any] = {"input": payload}
        try:
            yield record
            record["status"] = "ok"
        except Exception as exc:
            record["status"] = "error"
            record["error"] = repr(exc)
            raise
        finally:
            self.record(event_type, record)

    def history(self, limit: int = 50) -> list[dict[str, str]]:
        return [
            {
                "sha": c.hexsha[:10],
                "message": c.message.strip(),
                "when": c.committed_datetime.isoformat(),
            }
            for c in self.repo.iter_commits(max_count=limit)
        ]
