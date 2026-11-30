from __future__ import annotations

import hashlib
import json
import multiprocessing
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from arenas.compress import build, canon, hidden
from arenas.compress.sources import parse, rows
from arenas.pool import Pool, write

DEFAULT_HOLDOUT = 0.05


def load(path: Path) -> dict[str, Any]:
    recipe = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not recipe.get("sources"):
        raise ValueError(f"{path} lists no sources")
    for entry in recipe["sources"]:
        if entry.get("name") != "synth" and not entry.get("path"):
            raise ValueError(f"source {entry.get('name')} needs a path")
        if int(entry.get("sessions") or 0) < 1:
            raise ValueError(f"source {entry.get('name')} needs sessions above zero")
    return recipe


def _held_out(seed: int, family: str, share: float) -> bool:
    digest = hashlib.sha256(f"{seed}:{family}".encode()).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF < share


def _excluded(recipe: dict[str, Any], base: Path) -> set[str]:
    found: set[str] = set()
    for ledger in recipe.get("exclude") or []:
        path = Path(ledger)
        path = path if path.is_absolute() else base / path
        if not path.is_file():
            raise ValueError(f"exclude ledger {path} is missing")
        listed = hidden.read_ledger(path)
        if not listed:
            raise ValueError(f"exclude ledger {path} lists no sessions")
        found |= listed
    return found


def _source_path(entry: dict[str, Any], base: Path, min_tokens: int) -> Path:
    if str(entry["name"]) == "synth":
        low, high = entry.get("tokens") or [min_tokens, 95_000]
        return Path(f"{int(entry['sessions']) * 2}@{low}-{high}")
    path = Path(entry["path"])
    return path if path.is_absolute() else base / path


def _build_source(
    arena: str,
    seed: int,
    entry: dict[str, Any],
    path: Path,
    min_tokens: int,
    banned: set[str],
    count: Callable[[str], int] | None,
) -> tuple[Pool, dict[str, Any]]:
    name = str(entry["name"])
    return build.generate(
        arena,
        seed,
        int(entry["sessions"]),
        [(name, path)],
        min_tokens=int(entry.get("min_tokens") or min_tokens),
        exclude_ids=banned,
        only_resolved=bool(entry.get("resolved_only")),
        count=count,
        stem=f"{arena}-{name}",
    )


def mix(
    recipe: dict[str, Any],
    out: Path,
    *,
    base: Path = Path("."),
    count: Callable[[str], int] | None = None,
    jobs: int = 1,
) -> dict[str, Any]:
    arena = str(recipe.get("arena") or "ctx_compress")
    seed = int(recipe.get("seed") or 1)
    holdout = float(recipe.get("holdout", DEFAULT_HOLDOUT))
    min_tokens = int(recipe.get("min_tokens") or build.DEV_MIN_TOKENS)
    if count:
        measure, tokenizer = count, "custom"
    elif jobs > 1:
        measure, tokenizer = None, f"{build.TOKENIZER}@{build.TOKENIZER_REVISION[:8]}"
    else:
        measure, tokenizer = build.counter()
    banned = _excluded(recipe, base)
    entries = list(recipe["sources"])
    calls = [
        (arena, seed + i, e, _source_path(e, base, min_tokens), min_tokens, banned, measure)
        for i, e in enumerate(entries)
    ]
    seen: set[str] = set()
    train = Pool(arena_id=arena, seed=seed)
    dev = Pool(arena_id=arena, seed=seed)
    per_source: dict[str, Any] = {}
    executor = (
        ProcessPoolExecutor(
            max_workers=min(jobs, len(entries)), mp_context=multiprocessing.get_context("spawn")
        )
        if jobs > 1
        else None
    )
    try:
        built = (
            executor.map(_build_source, *zip(*calls, strict=True))
            if executor
            else (_build_source(*call) for call in calls)
        )
        for entry, (pool, report) in zip(entries, built, strict=True):
            name = str(entry["name"])
            duplicates = 0
            for item in pool.items:
                key = hashlib.sha256(item["task"]["user"].encode("utf-8")).hexdigest()
                if key in seen:
                    duplicates += 1
                    continue
                seen.add(key)
                target = dev if _held_out(seed, item["family"], holdout) else train
                target.items.append(item)
            report["duplicates"] = duplicates
            report["licence"] = entry.get("licence", "")
            report.pop("families", None)
            per_source[name] = report
    finally:
        if executor:
            executor.shutdown(cancel_futures=True)
    out.mkdir(parents=True, exist_ok=True)
    problems = build.check(train) + build.check(dev)
    write(train, out / "train")
    write(dev, out / "dev")
    summary = {
        "arena": arena,
        "seed": seed,
        "tokenizer": tokenizer,
        "holdout": holdout,
        "excluded_ids": len(banned),
        "train_items": len(train.items),
        "dev_items": len(dev.items),
        "train_families": len({i["family"] for i in train.items}),
        "dev_families": len({i["family"] for i in dev.items}),
        "input_tokens": build.stats([i["label"]["input_tokens"] for i in train.items]),
        "sources": per_source,
        "problems": len(problems),
    }
    (out / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if problems:
        (out / "problems.txt").write_text("\n".join(problems) + "\n", encoding="utf-8")
    return summary


def pairs(
    path: Path,
    out: Path,
    *,
    source: str = "swe_chat",
    count: Callable[[str], int] | None = None,
    max_input: int = build.MAX_INPUT_TOKENS,
    recipe: dict[str, Any] | None = None,
    base: Path = Path("."),
) -> dict[str, int]:
    measure = count or build.counter()[0]
    banned = _excluded(recipe, base) if recipe else set()
    seed = int(recipe.get("seed") or 1) if recipe else 0
    holdout = float(recipe.get("holdout", DEFAULT_HOLDOUT)) if recipe else 0.0
    out.mkdir(parents=True, exist_ok=True)
    counts = {
        "sessions": 0,
        "written": 0,
        "too_long": 0,
        "too_short": 0,
        "excluded": 0,
        "held_out": 0,
        "excluded_ids": len(banned),
    }
    with (out / "pairs.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows(path, source):
            summary = str(row.get("compaction_summary") or "")
            if not summary:
                continue
            counts["sessions"] += 1
            session = parse(row, source)
            if session.session_id in banned or session.session_id.split("#")[0] in banned:
                counts["excluded"] += 1
                continue
            if holdout and _held_out(seed, session.repo, holdout):
                counts["held_out"] += 1
                continue
            if not build.usable(session):
                counts["too_short"] += 1
                continue
            user = canon.render(session, len(session.steps))
            tokens = measure(user) + measure(canon.instruction(99999))
            if tokens > max_input:
                counts["too_long"] += 1
                continue
            handle.write(
                json.dumps(
                    {
                        "session_id": session.session_id,
                        "family": session.repo,
                        "task": {
                            "system": canon.instruction(build.budget_for(tokens)),
                            "user": user,
                        },
                        "input_tokens": tokens,
                        "reference": summary,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            counts["written"] += 1
    (out / "pairs_report.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    return counts
