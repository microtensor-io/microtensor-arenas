from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from arenas.compress import convert

DATASETS = {
    "openhands": {
        "repo": "nebius/SWE-rebench-openhands-trajectories",
        "match": "data/",
        "columns": ["instance_id", "trajectory", "resolved", "repo", "created_at", "exit_status"],
        "licence": "CC BY 4.0",
    },
    "coderforge": {
        "repo": "togethercomputer/CoderForge-Preview",
        "match": "trajectories/SWE_Rebench",
        "columns": ["trajectory_id", "messages", "reward", "image", "license", "finish_reason"],
        "licence": "per row (repository licence); keep permissive rows only",
    },
    "openswe": {
        "repo": "nvidia/Open-SWE-Traces",
        "match": "claude",
        "columns": [
            "instance_id",
            "repo",
            "license",
            "language",
            "trajectory_id",
            "messages",
            "resolved",
        ],
        "licence": "CC BY 4.0; per row repository licence, keep permissive rows only",
    },
    "swe_chat": {
        "repo": "SALT-NLP/SWE-chat",
        "licence": "ODC-BY; gated: accept the terms on Hugging Face and set HF_TOKEN",
    },
    "compact_bench": {
        "repo": "caijanfeng/compact-bench",
        "licence": "Apache 2.0 for the benchmark's own material; evaluation only",
    },
}
PERMISSIVE = convert.PERMISSIVE


def _keep(source: str, row: dict[str, Any]) -> bool:
    if source == "coderforge":
        return (
            str(row.get("license") or "").strip().lower() in PERMISSIVE
            and str(row.get("finish_reason") or "") != "error"
        )
    if source == "openswe":
        return str(row.get("license") or "").strip().lower() in PERMISSIVE
    return True


def _parquet_rows(
    source: str, out: Path, limit: int | None, shards: int | None, match: str | None
) -> int:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    spec = DATASETS[source]
    wanted = (match or spec["match"]).lower()
    names = sorted(
        n
        for n in HfApi().list_repo_files(spec["repo"], repo_type="dataset")
        if wanted in n.lower() and n.endswith(".parquet")
    )
    if not names:
        raise ValueError(f"no parquet files in {spec['repo']} match {wanted!r}; pass --match")
    if shards:
        names = names[:shards]
    out.mkdir(parents=True, exist_ok=True)
    written = 0
    for name in names:
        path = Path(hf_hub_download(spec["repo"], name, repo_type="dataset"))
        file = pq.ParquetFile(path)
        columns = [c for c in spec["columns"] if c in file.schema_arrow.names]
        target = out / (name.replace("/", "__").removesuffix(".parquet") + ".jsonl")
        with target.open("w", encoding="utf-8") as handle:
            for batch in file.iter_batches(batch_size=32, columns=columns):
                for row in batch.to_pylist():
                    if not _keep(source, row):
                        continue
                    handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                    written += 1
                    if limit and written >= limit:
                        return written
    return written


def _swe_chat(out: Path, limit: int | None, any_licence: bool) -> int:
    from huggingface_hub import HfApi, hf_hub_download

    repo = DATASETS["swe_chat"]["repo"]
    names = HfApi().list_repo_files(repo, repo_type="dataset")
    tables = sorted(
        n
        for n in names
        if n.endswith(".parquet")
        and Path(n).name.startswith("conversations")
        and "subagent" not in n
    )
    if not tables:
        raise ValueError(f"no conversations table in {repo}")
    conversations = [Path(hf_hub_download(repo, n, repo_type="dataset")) for n in tables]
    repositories = next((n for n in names if Path(n).name == "repositories.parquet"), None)
    counts = convert.swe_chat(
        conversations,
        out,
        repositories=(
            Path(hf_hub_download(repo, repositories, repo_type="dataset")) if repositories else None
        ),
        any_licence=any_licence,
        limit=limit,
    )
    (out / "convert.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    return counts["rows"]


def _compact_bench(out: Path) -> int:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        DATASETS["compact_bench"]["repo"], "e2/sessions.jsonl", repo_type="dataset"
    )
    return convert.compact_bench(Path(path), out)


def fetch(
    source: str,
    out: Path,
    limit: int | None = None,
    shards: int | None = None,
    *,
    match: str | None = None,
    any_licence: bool = False,
) -> int:
    if source == "swe_chat":
        return _swe_chat(out, limit, any_licence)
    if source == "compact_bench":
        return _compact_bench(out)
    return _parquet_rows(source, out, limit, shards, match)
