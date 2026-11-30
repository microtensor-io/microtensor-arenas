from __future__ import annotations

import pytest

from arenas import definition, spec

ARENA = "ctx_compress-3b-120k"


def test_item_rules_reach_the_server_definition_and_the_page() -> None:
    built = definition.build(ARENA, genesis_block=0)["definition"]
    assert built["item_rules"] == {"twins": ["slm"], "one_per_session": ["slm"]}
    granite = definition.build("ctx_compress-granite", genesis_block=0)["definition"]
    assert "item_rules" not in granite
    page = spec.markdown(spec.build(definition.load(ARENA)))
    assert "Only slm items come with a twin; system items have none." in page
    assert "Within slm, every original comes from a different session." in page
    assert "A metric ending in `_lb` is the one sided lower bound" in page


@pytest.mark.parametrize(
    ("block", "message"),
    [
        ({"twins": ["slm"], "per_family": ["slm"]}, "unknown key 'per_family'"),
        ({"twins": ["router"]}, "names 'router'"),
        ({"one_per_session": ["slm", "slm"]}, "repeats a pool"),
        ({"twins": "slm"}, "must be a list"),
    ],
)
def test_item_rules_refuse_unknown_keys_and_pools(block: dict[str, object], message: str) -> None:
    arena = definition.load(ARENA)
    arena["item_rules"] = block
    with pytest.raises(ValueError, match=message):
        definition.item_rules(arena)


def test_each_pool_can_have_its_own_paid_minimum() -> None:
    arena = definition.load(ARENA)
    assert definition.min_items(arena["scoring"], "slm") == 100
    assert definition.min_items(arena["scoring"], "system") == 95
    page = spec.markdown(spec.build(arena))
    assert "n ≥ 95 and S_sys > 0" in page and "n ≥ 100 and the paired lower bound" in page
    for bad in ({"slm": 100}, {"slm": 100, "system": 0}, "100"):
        broken = definition.raw(ARENA)
        broken["scoring"] = {**broken["scoring"], "min_items": bad}
        with pytest.raises(ValueError, match="min_items"):
            definition.scoring(broken)


def test_an_arena_can_pay_its_own_ranks_and_burn_the_unfilled_ones() -> None:
    arena = definition.load(ARENA)
    assert arena["scoring"]["rank_payout"] == [30, 20, 15, 12, 9, 7, 4, 3]
    assert arena["scoring"]["unpaid_ranks"] == "burn"
    page = spec.markdown(spec.build(arena))
    assert "the top eight eligible miners get 30%, 20%, 15%, 12%, 9%, 7%, 4% and 3%" in page
    assert "the shares of the unfilled ranks burn" in page
    granite = definition.load("ctx_compress-granite")
    assert "rank_payout" not in granite["scoring"]
    other = spec.markdown(spec.build(granite))
    assert "the top five eligible miners get 40%, 25%, 15%, 12% and 8%." in other
    for bad in ([30, 20], [20, 30, 50], [100, 0], "100"):
        broken = definition.raw(ARENA)
        broken["scoring"] = {**broken["scoring"], "rank_payout": bad}
        with pytest.raises(ValueError, match="rank_payout"):
            definition.scoring(broken)
    broken = definition.raw(ARENA)
    broken["scoring"] = {**broken["scoring"], "unpaid_ranks": "keep"}
    with pytest.raises(ValueError, match="unpaid_ranks"):
        definition.scoring(broken)
