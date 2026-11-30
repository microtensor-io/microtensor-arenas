from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

CONTINUED = "This session is being continued from a previous conversation"
SUMMARY_MARK = "Summary:"
BUCKETS = 64
SWE_CHAT_COLUMNS = [
    "session_id",
    "repo_id",
    "turn_number",
    "role",
    "turn_type",
    "content",
    "timestamp",
    "is_continuation",
    "tool_name",
    "tool_call_id",
    "tool_input_json",
    "file_path",
    "agent",
]
KEPT_TURNS = {"user_prompt", "assistant_response", "tool_use", "tool_result"}
SUMMARY_TURNS = {"user_prompt", "system_injected"}
PERMISSIVE = {
    "mit",
    "apache-2.0",
    "bsd-2-clause",
    "bsd-3-clause",
    "isc",
    "unlicense",
    "cc0-1.0",
    "0bsd",
    "mpl-2.0",
}


def _bucket(session_id: str, buckets: int) -> int:
    return int(hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:8], 16) % buckets


def _text(value: Any) -> str:
    return "" if value is None else str(value)


def is_continuation(row: Mapping[str, Any]) -> bool:
    if bool(row.get("is_continuation")):
        return True
    return _text(row.get("turn_type")) in SUMMARY_TURNS and _text(
        row.get("content")
    ).lstrip().startswith(CONTINUED)


def summary_of(continuation: str) -> str:
    at = continuation.find(SUMMARY_MARK)
    return continuation[at + len(SUMMARY_MARK) :].strip() if at >= 0 else continuation.strip()


def _root(paths: list[str]) -> str:
    absolute = sorted({p.replace("\\", "/") for p in paths if p and p.startswith("/")})
    if len(absolute) < 2:
        return ""
    common = os.path.commonpath(absolute)
    return common.rstrip("/") + "/" if common not in ("", "/") else ""


def repo_licences(path: Path | None) -> dict[str, str]:
    if path is None or not path.is_file():
        return {}
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    names = table.schema.names
    key = "repo_id" if "repo_id" in names else names[0]
    column = next((c for c in ("license_type", "license", "licence") if c in names), None)
    if column is None:
        return {}
    return {
        _text(r[key]): _text(r[column]).strip().lower()
        for r in table.select([key, column]).to_pylist()
    }


def _messages(rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []

    def add(role: str, block: dict[str, Any]) -> None:
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"].append(block)
        else:
            messages.append({"role": role, "content": [block]})

    for row in rows:
        kind = _text(row.get("turn_type"))
        content = _text(row.get("content"))
        if kind == "user_prompt" or is_continuation(row):
            add("user", {"type": "text", "text": content})
        elif kind == "assistant_response":
            add("assistant", {"type": "text", "text": content})
        elif kind == "tool_use":
            try:
                arguments = json.loads(_text(row.get("tool_input_json")) or "{}")
            except json.JSONDecodeError:
                arguments = {}
            add(
                "assistant",
                {
                    "type": "tool_use",
                    "id": _text(row.get("tool_call_id")),
                    "name": _text(row.get("tool_name")),
                    "input": arguments if isinstance(arguments, dict) else {},
                },
            )
        elif kind == "tool_result":
            add(
                "user",
                {
                    "type": "tool_result",
                    "tool_use_id": _text(row.get("tool_call_id")),
                    "content": content,
                },
            )
    return messages


def swe_chat_session(rows: list[Mapping[str, Any]], licence: str = "") -> Iterator[dict[str, Any]]:
    ordered = sorted(
        (r for r in rows if _text(r.get("turn_type")) in KEPT_TURNS or is_continuation(r)),
        key=lambda r: int(r.get("turn_number") or 0),
    )
    if not ordered:
        return
    first = ordered[0]
    session_id = _text(first.get("session_id"))
    root = _root([_text(r.get("file_path")) for r in ordered])
    base = {
        "repo": _text(first.get("repo_id")),
        "root": root,
        "recorded_at": _text(first.get("timestamp")),
        "agent": _text(first.get("agent")),
        "license": licence,
    }
    segment: list[Mapping[str, Any]] = []
    part = 0
    for row in ordered:
        boundary = is_continuation(row)
        if boundary and segment:
            yield {
                **base,
                "session_id": f"{session_id}#{part}",
                "messages": _messages(segment),
                "compaction_summary": summary_of(_text(row.get("content"))),
            }
            part += 1
            segment = []
        segment.append(row)
    if segment:
        yield {**base, "session_id": f"{session_id}#{part}", "messages": _messages(segment)}


def swe_chat(
    conversations: list[Path],
    out: Path,
    *,
    repositories: Path | None = None,
    any_licence: bool = False,
    buckets: int = BUCKETS,
    limit: int | None = None,
) -> dict[str, int]:
    import pyarrow.parquet as pq

    licences = repo_licences(repositories)
    out.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="swe_chat_", dir=out))
    handles = [(scratch / f"{i:03d}.jsonl").open("w", encoding="utf-8") for i in range(buckets)]
    counts = {"entries": 0, "sessions": 0, "rows": 0, "compactions": 0}
    try:
        for path in conversations:
            file = pq.ParquetFile(path)
            columns = [c for c in SWE_CHAT_COLUMNS if c in file.schema_arrow.names]
            for batch in file.iter_batches(batch_size=4096, columns=columns):
                for row in batch.to_pylist():
                    if _text(row.get("turn_type")) not in KEPT_TURNS and not is_continuation(row):
                        continue
                    licence = licences.get(_text(row.get("repo_id")), "")
                    if licences and not any_licence and licence not in PERMISSIVE:
                        continue
                    sid = _text(row.get("session_id"))
                    handles[_bucket(sid, buckets)].write(json.dumps(row, default=str) + "\n")
                    counts["entries"] += 1
        for handle in handles:
            handle.close()
        with (out / "sessions.jsonl").open("w", encoding="utf-8") as target:
            for i in range(buckets):
                grouped: dict[str, list[dict[str, Any]]] = {}
                with (scratch / f"{i:03d}.jsonl").open(encoding="utf-8") as source:
                    for line in source:
                        row = json.loads(line)
                        grouped.setdefault(_text(row.get("session_id")), []).append(row)
                for sid in sorted(grouped):
                    licence = licences.get(_text(grouped[sid][0].get("repo_id")), "")
                    counts["sessions"] += 1
                    for session in swe_chat_session(grouped[sid], licence):
                        target.write(json.dumps(session, ensure_ascii=False) + "\n")
                        counts["rows"] += 1
                        counts["compactions"] += int("compaction_summary" in session)
                    if limit and counts["sessions"] >= limit:
                        return counts
    finally:
        for handle in handles:
            if not handle.closed:
                handle.close()
        shutil.rmtree(scratch, ignore_errors=True)
    return counts


def compact_bench(sessions: Path, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    written = 0
    with (
        sessions.open(encoding="utf-8") as source,
        (out / "sessions.jsonl").open("w", encoding="utf-8") as target,
    ):
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            history = row.get("H") or []
            if not isinstance(history, list) or not history:
                continue
            target.write(
                json.dumps(
                    {
                        "session_id": f"cb-{row.get('sample_id')}",
                        "repo": _text(row.get("repo") or row.get("sample_id")),
                        "agent": _text(row.get("client")),
                        "messages": history,
                        "atoms": row.get("atoms") or [],
                        "license": "apache-2.0",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 1
    return written
