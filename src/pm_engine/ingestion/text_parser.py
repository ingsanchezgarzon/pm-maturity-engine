"""Parse unstructured plain-text traces (status reports, commits, chat logs).

Accepted line format (pipe-separated, the export shape of most log dumps):

    2024-03-01T10:00:00 | status_report | alice | Sprint slipped by 3 days ...
    2024-03-01T11:42:10 | git_commit    | bob   | fix: hotpatch scope creep in module X
    2024-03-01T12:05:00 | chat          | carol | who owns the interface spec now??

Free-form text without the pipe structure is accepted too: it becomes a
status_report trace timestamped with `default_timestamp`.
"""

from __future__ import annotations

from datetime import datetime

from pm_engine.schemas import TraceEvent, TraceSource


def parse_trace_lines(
    project_id: str,
    lines: list[str],
    default_timestamp: datetime | None = None,
) -> list[TraceEvent]:
    events: list[TraceEvent] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 4:
            timestamp = datetime.fromisoformat(parts[0])
            source = TraceSource(parts[1].lower())
            author = parts[2] or None
            text = "|".join(parts[3:]).strip()
        else:
            if default_timestamp is None:
                raise ValueError(
                    f"unstructured trace line requires default_timestamp: {line[:60]!r}"
                )
            timestamp, source, author, text = default_timestamp, TraceSource.STATUS_REPORT, None, line
        events.append(
            TraceEvent(
                project_id=project_id,
                source=source,
                timestamp=timestamp,
                author=author,
                text=text,
            )
        )
    return events
