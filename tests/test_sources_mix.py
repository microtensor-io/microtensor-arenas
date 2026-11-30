import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from arenas.compress import build, canon, convert, mix, sources, synth

ARENA = "ctx_compress-3b-120k"
CONTINUED = (
    "This session is being continued from a previous conversation that ran out of context. "
    "Analysis:\nthinking out loud\nSummary:\n1. Primary Request and Intent: fix the parser"
)


def count(text: str) -> int:
    return max(1, len(text) // 4)


def test_openswe_rows_pair_results_in_order():
    row = {
        "trajectory_id": "t-1",
        "instance_id": "raimon49__pip-licenses-64",
        "repo": "raimon49/pip-licenses",
        "license": "MIT",
        "resolved": 1,
        "messages": [
            {"role": "system", "content": "you are an agent"},
            {"role": "user", "content": "Fix the licence column"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "private",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "Read",
                            "arguments": json.dumps({"file_path": "/testbed/piplicenses.py"}),
                        },
                    }
                ],
            },
            {"role": "tool", "content": "def main():\n    pass"},
        ],
    }
    session = sources.parse(row, "openswe")
    assert session.repo == "pip-licenses" and session.resolved is True
    assert [step.role for step in session.steps] == ["user", "agent", "tool"]
    rendered = canon.render(session, len(session.steps))
    assert "[tool_use kind=read name=Read path=piplicenses.py]" in rendered
    assert "private" not in rendered


def _entry(sid, n, kind, content="", **extra):
    role = {"user_prompt": "user", "assistant_response": "assistant"}.get(kind, kind)
    return {
        "session_id": sid,
        "repo_id": extra.pop("repo", "acme/widgets"),
        "turn_number": n,
        "role": role,
        "turn_type": kind,
        "content": content,
        "timestamp": "2026-09-01T10:00:00",
        "is_continuation": extra.pop("continuation", False),
        "tool_name": extra.get("tool_name"),
        "tool_call_id": extra.get("tool_call_id"),
        "tool_input_json": extra.get("tool_input_json"),
        "file_path": extra.get("file_path"),
        "agent": "Claude Code",
    }


def _swe_chat_table(tmp_path):
    read = json.dumps({"file_path": "/home/dev/widgets/src/app.py"})
    write = json.dumps({"file_path": "/home/dev/widgets/tests/test_app.py"})
    entries = [
        _entry("s1", 0, "user_prompt", "Fix the parser"),
        _entry("s1", 1, "assistant_thinking", "hidden thought"),
        _entry("s1", 2, "assistant_response", "Reading it."),
        _entry(
            "s1",
            3,
            "tool_use",
            read,
            tool_name="Read",
            tool_call_id="c1",
            tool_input_json=read,
            file_path="/home/dev/widgets/src/app.py",
        ),
        _entry("s1", 4, "tool_result", "def parse():\n    raise ValueError", tool_call_id="c1"),
        _entry("s1", 5, "system_injected", "<system-reminder>noise</system-reminder>"),
        _entry("s1", 6, "system_injected", CONTINUED, continuation=True),
        _entry(
            "s1",
            7,
            "tool_use",
            write,
            tool_name="Write",
            tool_call_id="c2",
            tool_input_json=write,
            file_path="/home/dev/widgets/tests/test_app.py",
        ),
        _entry("s1", 8, "tool_result", "ok", tool_call_id="c2"),
        _entry("s2", 0, "user_prompt", "GPL repo", repo="gnu/thing"),
    ]
    path = tmp_path / "conversations.parquet"
    pq.write_table(pa.Table.from_pylist(entries), path)
    repos = tmp_path / "repositories.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"repo_id": "acme/widgets", "license_type": "MIT"},
                {"repo_id": "gnu/thing", "license_type": "GPL-3.0"},
            ]
        ),
        repos,
    )
    return path, repos


def test_swe_chat_splits_at_compaction_and_keeps_the_real_summary(tmp_path):
    table, repos = _swe_chat_table(tmp_path)
    counts = convert.swe_chat([table], tmp_path / "out", repositories=repos, buckets=4)
    assert counts["rows"] == 2 and counts["compactions"] == 1
    lines = (tmp_path / "out" / "sessions.jsonl").read_text(encoding="utf-8").splitlines()
    before, after = (json.loads(line) for line in lines)
    assert before["session_id"] == "s1#0" and after["session_id"] == "s1#1"
    assert before["compaction_summary"] == "1. Primary Request and Intent: fix the parser"
    assert before["license"] == "mit"
    session = sources.parse(before, "swe_chat")
    assert [step.role for step in session.steps] == ["user", "agent", "tool"]
    rendered = canon.render(session, len(session.steps))
    assert "path=src/app.py" in rendered
    assert "hidden thought" not in rendered and "noise" not in rendered
    resumed = sources.parse(after, "swe_chat")
    assert resumed.steps[0].text.startswith("This session is being continued")
    assert not list((tmp_path / "out").glob("swe_chat_*"))


def test_compact_bench_rows_keep_their_history(tmp_path):
    raw = tmp_path / "sessions.jsonl"
    history = [
        {"role": "user", "content": "rename the flag"},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "pytest"}}
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "1 passed"}],
        },
    ]
    raw.write_text(
        json.dumps({"sample_id": 7, "client": "claude-code", "H": history, "atoms": []}) + "\n",
        encoding="utf-8",
    )
    assert convert.compact_bench(raw, tmp_path / "out") == 1
    row = json.loads((tmp_path / "out" / "sessions.jsonl").read_text(encoding="utf-8"))
    session = sources.parse(row, "compact_bench")
    assert session.session_id == "cb-7"
    assert session.steps[1].calls[0].kind == "test"


def _synth_as(tmp_path, name, seed, sessions):
    folder = tmp_path / name
    folder.mkdir()
    with (folder / "rows.jsonl").open("w", encoding="utf-8") as handle:
        for row in synth.rows(seed, sessions, (20_000, 26_000), workers=1):
            row["session_id"] = f"{name}-{row['session_id']}"
            handle.write(json.dumps(row) + "\n")
    return folder


def test_mix_holds_out_families_and_skips_hidden_sessions(tmp_path):
    real = _synth_as(tmp_path, "swe_chat", "gamma", 4)
    first = json.loads((real / "rows.jsonl").read_text(encoding="utf-8").splitlines()[0])
    ledger = tmp_path / "ledger.tsv"
    ledger.write_text(f"{first['session_id']}\thidden-epoch-0\n", encoding="utf-8")
    recipe = {
        "arena": ARENA,
        "seed": 5,
        "holdout": 0.5,
        "min_tokens": 2_000,
        "exclude": [str(ledger)],
        "sources": [
            {"name": "swe_chat", "path": str(real), "sessions": 3},
            {"name": "synth", "sessions": 2, "tokens": [20_000, 26_000]},
        ],
    }
    summary = mix.mix(recipe, tmp_path / "set", count=count)
    assert summary["problems"] == 0
    assert summary["sources"]["swe_chat"]["skipped"]["excluded"] == 1
    train = (tmp_path / "set" / "train" / "items.jsonl").read_text(encoding="utf-8")
    dev = (tmp_path / "set" / "dev" / "items.jsonl").read_text(encoding="utf-8")
    items = [json.loads(line) for line in (train + dev).splitlines() if line]
    assert first["session_id"] not in {i["label"]["instance"] for i in items}
    train_families = {json.loads(line)["family"] for line in train.splitlines() if line}
    dev_families = {json.loads(line)["family"] for line in dev.splitlines() if line}
    assert not train_families & dev_families
    assert summary["train_items"] + summary["dev_items"] == len(items)
    assert len({i["item_id"] for i in items}) == len(items)


def test_mix_in_parallel_writes_the_same_set(tmp_path):
    first = _synth_as(tmp_path, "swe_chat", "omega", 3)
    second = _synth_as(tmp_path, "claude_code", "sigma", 3)
    recipe = {
        "arena": ARENA,
        "seed": 9,
        "holdout": 0.5,
        "min_tokens": 2_000,
        "sources": [
            {"name": "swe_chat", "path": str(first), "sessions": 2},
            {"name": "claude_code", "path": str(second), "sessions": 2},
        ],
    }
    one = mix.mix(recipe, tmp_path / "one", count=count)
    two = mix.mix(recipe, tmp_path / "two", count=count, jobs=2)
    for split in ("train", "dev"):
        written = (tmp_path / "one" / split / "items.jsonl").read_text(encoding="utf-8")
        assert written == (tmp_path / "two" / split / "items.jsonl").read_text(encoding="utf-8")
    assert {k: v for k, v in one.items() if k != "sources"} == {
        k: v for k, v in two.items() if k != "sources"
    }


def test_pairs_carry_the_reference_summary(tmp_path):
    folder = _synth_as(tmp_path, "swe_chat", "delta", 1)
    row = json.loads((folder / "rows.jsonl").read_text(encoding="utf-8"))
    row["compaction_summary"] = "1. Primary Request and Intent: the real one"
    (folder / "rows.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    counts = mix.pairs(folder, tmp_path / "pairs", count=count)
    assert counts["written"] == 1
    pair = json.loads((tmp_path / "pairs" / "pairs.jsonl").read_text(encoding="utf-8"))
    assert pair["reference"].endswith("the real one")
    assert pair["task"]["user"].startswith("<session>")
    assert pair["input_tokens"] <= build.MAX_INPUT_TOKENS
    ledger = tmp_path / "ledger.tsv"
    ledger.write_text(f"{row['session_id']}\thidden-epoch-0\n", encoding="utf-8")
    recipe = {"seed": 5, "holdout": 0.0, "exclude": [str(ledger)]}
    skipped = mix.pairs(folder, tmp_path / "skipped", count=count, recipe=recipe)
    assert (skipped["excluded"], skipped["written"], skipped["excluded_ids"]) == (1, 0, 1)
    other = tmp_path / "other.tsv"
    other.write_text("another-session\thidden-epoch-0\n", encoding="utf-8")
    recipe = {"seed": 5, "holdout": 1.0, "exclude": [str(other)]}
    held = mix.pairs(folder, tmp_path / "held", count=count, recipe=recipe)
    assert (held["held_out"], held["written"]) == (1, 0)
    with pytest.raises(ValueError):
        mix.pairs(folder, tmp_path / "none", count=count, recipe={"exclude": [str(tmp_path / "x")]})
