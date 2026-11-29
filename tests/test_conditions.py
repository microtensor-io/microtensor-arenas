from __future__ import annotations

import copy
from typing import Any

import pytest

from arenas import definition, spec

ARENA = "ctx_compress-granite"
BLOCK: dict[str, Any] = {
    "baseline": {
        "model": "org/baseline-model",
        "revision": "0123456789abcdef0123456789abcdef01234567",
    },
    "rules": [
        {
            "name": "no_worse_than_baseline",
            "metric": "pass_rate",
            "params": {"part": "slm"},
            "against": "baseline",
            "compare": "at_least",
            "margin": -0.02,
        },
        {
            "name": "one_percent_lead",
            "metric": "mean_item_score",
            "against": "baseline",
            "compare": "above",
            "ratio": 1.01,
            "pools": ["slm"],
        },
        {
            "name": "fast_enough",
            "metric": "p95_latency_ms",
            "params": {"field": "ttft_ms"},
            "against": "baseline",
            "compare": "at_most",
            "margin": 50,
            "pools": ["slm", "system"],
        },
        {
            "name": "few_inventions",
            "metric": "context_compression.hallucination",
            "against": 0.05,
            "compare": "at_most",
        },
    ],
}


def with_block(block: dict[str, Any]) -> dict[str, Any]:
    arena = definition.load(ARENA)
    arena["conditions"] = copy.deepcopy(block)
    return arena


def test_arenas_without_conditions_are_unchanged() -> None:
    for arena_id in definition.arena_ids():
        arena = definition.load(arena_id)
        if "conditions" in arena:
            continue
        held = (definition.folder(arena_id) / "ARENA.md").read_text(encoding="utf-8")
        assert spec.markdown(spec.build(arena)) == held
        body = definition.build(arena_id, genesis_block=1, sample_database="0" * 64)
        assert "conditions" not in body["definition"]


def test_conditions_reach_the_definition_and_the_page(monkeypatch: pytest.MonkeyPatch) -> None:
    held = definition.raw(ARENA)
    monkeypatch.setattr(definition, "raw", lambda _: {**copy.deepcopy(held), "conditions": BLOCK})
    body = definition.build(ARENA, genesis_block=1)["definition"]
    assert body["conditions"] == BLOCK
    page = spec.markdown(body["spec"])
    assert "**Conditions to be ranked**" in page
    assert "Baseline: `org/baseline-model` at `0123456789ab`" in page
    for row in (
        "| `no_worse_than_baseline` | `pass_rate` | part = slm | measured ≥ baseline − 0.02 | all |",
        "| `one_percent_lead` | `mean_item_score` | none | measured > baseline × 1.01 | slm |",
        "| `fast_enough` | `p95_latency_ms` | field = ttft_ms | measured ≤ baseline + 50 | slm, system |",
        "| `few_inventions` | `context_compression.hallucination` | none | measured ≤ 0.05 | all |",
        "target = reference × ratio + margin",
    ):
        assert row in page
    moved = definition.build(ARENA, genesis_block=1, reference_slm_revision="f" * 40)
    assert moved["definition"]["conditions"]["baseline"] == BLOCK["baseline"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda b: b.update(extra=1), "unknown key"),
        (lambda b: b["baseline"].update(revision="main"), "40 hex"),
        (lambda b: b["baseline"].update(model="no-slash"), "repository id"),
        (lambda b: b.update(rules=[]), "at least one condition"),
        (lambda b: b["rules"][0].pop("compare"), "compare is required"),
        (lambda b: b["rules"][0].update(compare="ratio_at_least"), "compare must be one of"),
        (lambda b: b["rules"][0].update(threshold=0.1), "unknown key"),
        (lambda b: b["rules"][0].update(against="frontier"), "baseline or a number"),
        (lambda b: b["rules"][1].update(ratio=0), "ratio must be"),
        (lambda b: b["rules"][0].update(margin="small"), "margin must be"),
        (lambda b: b["rules"][1].update(pools=["router"]), "pools names"),
        (lambda b: b["rules"][1].update(pools=[]), "at least one pool"),
        (lambda b: b["rules"][2].update(pools=["slm", "slm"]), "repeats a pool"),
        (lambda b: b["rules"][1].update(name="no_worse_than_baseline"), "repeats a name"),
        (lambda b: b["rules"][0]["params"].update(part=[1]), "text, a flag or a finite"),
    ],
)
def test_conditions_block_is_validated(change: Any, message: str) -> None:
    broken = copy.deepcopy(BLOCK)
    change(broken)
    with pytest.raises(ValueError, match=message):
        definition.conditions(with_block(broken))
    assert definition.conditions(with_block(BLOCK)) == BLOCK
