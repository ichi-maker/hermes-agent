"""Behavior tests for ``hermes_cli.model_free_filter`` (``model_catalog.free_only``)."""

from __future__ import annotations

from hermes_cli.model_free_filter import (
    filter_model_ids_for_provider,
    filter_rows_free_only,
    model_is_free,
    price_entry_state,
)


_GEMINI_LIVE = [
    "gemini-3-flash-preview", "gemini-3.1-flash-lite-preview", "gemini-3.1-flash-lite",
    "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.6-flash",
    "gemini-flash-lite-latest",
    # Paid / quota-exhausted / retired models stay hidden.
    "gemini-3.1-pro-preview", "gemini-4-neon", "gemini-4-carbon", "gemini-4-argon",
    "gemini-3.7-flash", "gemini-3.8-flash", "gemini-4-hydrogen", "gemini-flash-latest",
    "gemini-2.5-flash", "gemini-2.5-pro",
]


def test_gemini_freemium_allowlist_keeps_responding_models_only():
    kept = filter_model_ids_for_provider("gemini", list(_GEMINI_LIVE), free_only=True)
    assert kept == [
        "gemini-3-flash-preview", "gemini-3.1-flash-lite-preview", "gemini-3.1-flash-lite",
        "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.6-flash",
        "gemini-flash-lite-latest",
    ]
    # Alias slug resolves to the same Gemini provider.
    assert filter_model_ids_for_provider("google", list(_GEMINI_LIVE), free_only=True) == kept


def test_gemini_allowlist_does_not_leak_to_other_providers():
    assert not model_is_free("openrouter", "gemini-3.5-flash")
    assert filter_model_ids_for_provider(
        "openrouter", ["gemini-3.5-flash", "z-ai/glm-5.3:free"], free_only=True,
    ) == ["z-ai/glm-5.3:free"]


def test_dash_free_suffix_is_recognized_as_free():
    # TokenRouter's free SKUs use ``-free`` (e.g. deepseek-v4.1-flash-1214-free).
    ids = [
        "deepseek/deepseek-v4.1-flash-1214-free",
        "z-ai/glm-5.3-flash-free",
        "paid/model",
    ]
    assert filter_model_ids_for_provider("tokenrouter", ids, free_only=True) == ids[:2]
    assert model_is_free("tokenrouter", "deepseek/deepseek-v4.1-flash-1214-free")
    assert not model_is_free("tokenrouter", "paid/model")


def test_free_only_disabled_leaves_models_and_rows_untouched():
    ids = ["gemini-4-neon", "paid/model"]
    assert filter_model_ids_for_provider("gemini", list(ids), free_only=False) == ids
    rows = [{"slug": "openrouter", "models": ["paid/model"], "total_models": 1}]
    assert filter_rows_free_only(rows, free_only=False) is rows


def test_price_entry_state_accepts_zero_and_rejects_positive_fields():
    assert price_entry_state({"prompt": 0, "completion": 0, "request": 0}) == "free"
    assert price_entry_state({"prompt": "$0.00", "completion": "free"}) == "free"
    assert price_entry_state({"prompt": 0, "completion": 0, "request": 0.01}) == "paid"
    assert price_entry_state({"name": "whatever"}) == "unknown"


def test_filter_rows_keeps_gemini_freemium_and_drops_paid_rows():
    rows = [
        {"slug": "gemini", "models": list(_GEMINI_LIVE), "total_models": len(_GEMINI_LIVE),
         "unavailable_models": ["gemini-3.6-flash"], "pricing_pending": True},
        {"slug": "openai", "models": ["gpt-5.4"], "total_models": 1},
    ]
    kept = filter_rows_free_only(rows, free_only=True, with_pricing=True)
    assert [row["slug"] for row in kept] == ["gemini"]
    gemini = kept[0]
    assert gemini["models"] == [
        "gemini-3-flash-preview", "gemini-3.1-flash-lite-preview", "gemini-3.1-flash-lite",
        "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.6-flash",
        "gemini-flash-lite-latest",
    ]
    assert gemini["total_models"] == 7
    assert gemini["unavailable_models"] == []
    assert all(gemini["pricing"][mid]["free"] is True for mid in gemini["models"])
    assert "pricing_pending" not in gemini
