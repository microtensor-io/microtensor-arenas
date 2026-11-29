from __future__ import annotations

import copy
from typing import Any

import pytest

from arenas import definition, spec

ARENA = "ctx_compress-granite"
RULES = {"twins": ["system"], "one_per_session": ["system"]}


def _with(monkeypatch: pytest.MonkeyPatch, **extra: Any) -> None:
    held = definition.raw(ARENA)

    def raw(_: str) -> dict[str, Any]:
        arena = copy.deepcopy(held)
        for key, value in extra.items():
            arena[key] = {**arena[key], **value} if key == "scoring" else value
        return arena

    monkeypatch.setattr(definition, "raw", raw)


def test_arenas_without_item_rules_keep_their_definition() -> None:
    assert "item_rules" not in definition.build(ARENA, genesis_block=0)["definition"]


def test_item_rules_reach_the_server_definition_and_the_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _with(monkeypatch, item_rules=RULES)
    built = definition.build(ARENA, genesis_block=0)["definition"]
    assert built["item_rules"] == RULES
    page = spec.markdown(spec.build(definition.load(ARENA)))
    assert "Only system items come with a twin; slm items have none." in page
    assert "Within system, every original comes from a different session." in page


@pytest.mark.parametrize(
    ("block", "message"),
    [
        ({"twins": ["system"], "per_family": ["system"]}, "unknown key 'per_family'"),
        ({"twins": ["router"]}, "names 'router'"),
        ({"one_per_session": ["system", "system"]}, "repeats a pool"),
        ({"twins": "system"}, "must be a list"),
    ],
)
def test_item_rules_refuse_unknown_keys_and_pools(block: dict[str, object], message: str) -> None:
    arena = definition.load(ARENA)
    arena["item_rules"] = block
    with pytest.raises(ValueError, match=message):
        definition.item_rules(arena)


def test_each_pool_can_have_its_own_paid_minimum(monkeypatch: pytest.MonkeyPatch) -> None:
    _with(monkeypatch, scoring={"min_items": {"slm": 40, "system": 45}})
    arena = definition.load(ARENA)
    assert definition.min_items(arena["scoring"], "slm") == 40
    assert definition.min_items(arena["scoring"], "system") == 45
    page = spec.markdown(spec.build(arena))
    assert "n ≥ 45 and S_sys > 0" in page and "n ≥ 40 and the paired lower bound" in page
    for bad in ({"slm": 40}, {"slm": 40, "system": 0}, "40"):
        broken = definition.raw(ARENA)
        broken["scoring"] = {**broken["scoring"], "min_items": bad}
        with pytest.raises(ValueError, match="min_items"):
            definition.scoring(broken)


def test_an_arena_can_pay_its_own_ranks_and_burn_the_unfilled_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    default = spec.markdown(spec.build(definition.load(ARENA)))
    assert "the top five eligible miners get 40%, 25%, 15%, 12% and 8%." in default
    _with(monkeypatch, scoring={"rank_payout": [50, 30, 20], "unpaid_ranks": "burn"})
    arena = definition.load(ARENA)
    assert arena["scoring"]["rank_payout"] == [50, 30, 20]
    assert arena["scoring"]["unpaid_ranks"] == "burn"
    page = spec.markdown(spec.build(arena))
    assert "the top three eligible miners get 50%, 30% and 20%." in page
    assert "the shares of the unfilled ranks burn" in page
    for bad in ([30, 20], [20, 30, 50], [100, 0], "100"):
        broken = definition.raw(ARENA)
        broken["scoring"] = {**broken["scoring"], "rank_payout": bad}
        with pytest.raises(ValueError, match="rank_payout"):
            definition.scoring(broken)
    broken = definition.raw(ARENA)
    broken["scoring"] = {**broken["scoring"], "unpaid_ranks": "keep"}
    with pytest.raises(ValueError, match="unpaid_ranks"):
        definition.scoring(broken)
