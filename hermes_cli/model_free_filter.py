"""Free-only model filtering for every picker surface.

Enabled with ``model_catalog.free_only: true``.  The filter is deliberately shared by the TUI,
dashboard, classic CLI ``/model``, messaging-gateway pickers and the ``hermes model`` setup flows so
"only free models" means the same thing everywhere: keep a model only when its catalog pricing
proves it costs nothing (``$0`` prompt and completion, plus any request/image/audio/cache fields), a
provider explicitly marks the row as a free-tier row, the endpoint is local/self-hosted, the id
carries the standard ``:free`` SKU suffix, or it is a Gemini free-tier model on the Gemini API key
provider (models.dev lists list prices for every Gemini model, so those need an explicit free-tier
allowlist).  Models without pricing evidence are treated as not free, which is what lets a paid-only
provider drop out of the picker instead of leaking paid rows through an unknown-pricing gap.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)

_PRICE_KEYS = frozenset({
    "prompt", "completion", "request", "input", "output",
    "image", "image_output", "web_search", "audio", "audio_output",
    "input_audio", "output_audio", "input_audio_cache", "internal_reasoning",
    "reasoning", "cache_read", "cache_write",
    "input_cache_read", "input_cache_write", "input_cache_write_1h",
})
_CONTAINER_PRICE_KEYS = frozenset({"context_over_200k", "tiers", "overrides"})
_NUMBER_RE = re.compile(r"^[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?$")
_LOCAL_PROVIDERS = frozenset({
    "local", "llamacpp", "llama.cpp", "llama-cpp", "lmstudio", "ollama", "vllm",
})
_GEMINI_PROVIDERS = frozenset({"gemini", "google", "google-gemini", "google-ai-studio"})
# Gemini API keys include a free tier for Flash-class models, but models.dev publishes list prices
# for every Gemini chat model. This allowlist is the free-tier set verified to answer on a
# free-tier key; paid/quota-exhausted models and retired slugs stay out under free-only.
_GEMINI_FREEMIUM_MODELS = frozenset({
    "gemini-3-flash-preview",
    "gemini-3.1-flash-lite",
    "gemini-3.1-flash-lite-preview",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-flash-lite-latest",
    "gemini-robotics-er-2-preview",
})


def free_only_enabled(config: Optional[dict] = None) -> bool:
    """True when ``model_catalog.free_only`` is enabled for the active profile.

    ``config`` lets a caller that already snapshotted the read-only config (the shared inventory
    builders) avoid a second config read.
    """
    if isinstance(config, dict):
        cfg = config
    else:
        try:
            from hermes_cli.config import load_config_readonly

            cfg = load_config_readonly() or {}
        except Exception:
            try:
                from hermes_cli.config import load_config

                cfg = load_config() or {}
            except Exception:
                return False
    catalog = cfg.get("model_catalog") if isinstance(cfg, dict) else None
    if not isinstance(catalog, dict):
        return False
    return bool(catalog.get("free_only"))


def _numeric_values(value: Any):
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        if math.isfinite(float(value)):
            yield float(value)
        return
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in {"free", "$0", "$0.00"}:
            yield 0.0
            return
        if text.startswith("$"):
            text = text[1:].replace(",", "").strip()
        if _NUMBER_RE.match(text):
            try:
                number = float(text)
            except ValueError:
                return
            if math.isfinite(number):
                yield number
        return
    if isinstance(value, dict):
        for item in value.values():
            yield from _numeric_values(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _numeric_values(item)


def _collect_price_numbers(mapping: Any) -> list[float]:
    values: list[float] = []
    if isinstance(mapping, list):
        for item in mapping:
            values.extend(_collect_price_numbers(item))
        return values
    if not isinstance(mapping, dict):
        return values
    for key, value in mapping.items():
        lowered = str(key).strip().lower()
        if lowered in _CONTAINER_PRICE_KEYS:
            values.extend(_collect_price_numbers(value))
        elif lowered in _PRICE_KEYS or lowered.startswith("input_cache"):
            values.extend(_numeric_values(value))
    return values


def price_entry_state(entry: Any) -> str:
    """Return ``"free"``, ``"paid"`` or ``"unknown"`` for a pricing/cost mapping.

    Only price-shaped keys participate so metadata cheek-by-jowl with pricing in a catalog row
    (``billing_mode``, ``name``, ``usage_multiplier``, sale ``original``) cannot turn a free row into
    a paid one or vice versa.  Any positive/non-zero price field (including request/image/audio and
    context-tier overrides) means the model is not unconditionally free.
    """
    if not isinstance(entry, dict):
        return "unknown"
    values = _collect_price_numbers(entry)
    if not values:
        return "unknown"
    return "free" if all(number == 0 for number in values) else "paid"


def _models_dev_cost_state(provider: str, model_id: str, metadata_config: Optional[dict] = None) -> str:
    try:
        from agent import models_dev

        models = models_dev._get_provider_models(provider, config=metadata_config)
    except Exception:
        return "unknown"
    if not isinstance(models, dict):
        return "unknown"
    entry = models.get(model_id)
    if not isinstance(entry, dict):
        lowered = str(model_id or "").lower()
        entry = next((value for key, value in models.items()
                      if isinstance(value, dict) and str(key).lower() == lowered), None)
    if not isinstance(entry, dict):
        return "unknown"
    cost = entry.get("cost")
    return price_entry_state(cost) if isinstance(cost, dict) else "unknown"


def model_is_free(
    provider: str,
    model_id: str,
    *,
    raw_pricing: Optional[dict] = None,
    row_pricing: Optional[dict] = None,
    metadata_config: Optional[dict] = None,
    free_tier_row: bool = False,
    local_endpoint: bool = False,
) -> bool:
    """Whether *model_id* on *provider* is unconditionally free by the shared picker rule."""
    if free_tier_row or local_endpoint:
        return True
    if not isinstance(model_id, str) or not model_id.strip():
        return False
    if (
        str(provider or "").strip().lower() in _GEMINI_PROVIDERS
        and model_id.strip().lower() in _GEMINI_FREEMIUM_MODELS
    ):
        return True

    # Prefer the provider's raw pricing when available: its full price block carries request/image/
    # audio/cache fields that the simplified picker row pricing (prompt/completion only) omits.
    if isinstance(raw_pricing, dict):
        entry = raw_pricing.get(model_id)
        if isinstance(entry, dict):
            state = price_entry_state(entry)
            if state != "unknown":
                return state == "free"
        # Raw catalogs usually use the exact id; tolerate a case-only difference.
        lowered = model_id.lower()
        for key, entry in raw_pricing.items():
            if str(key).lower() == lowered and isinstance(entry, dict):
                state = price_entry_state(entry)
                if state != "unknown":
                    return state == "free"
                break

    if isinstance(row_pricing, dict):
        entry = row_pricing.get(model_id)
        if isinstance(entry, dict):
            if isinstance(entry.get("free"), bool):
                return bool(entry["free"])
            state = price_entry_state(entry)
            if state != "unknown":
                return state == "free"

    lowered = model_id.strip().lower()
    if lowered.endswith(":free") or lowered.endswith("-free"):
        return True

    state = _models_dev_cost_state(provider, model_id, metadata_config)
    if state != "unknown":
        return state == "free"
    return False


def _row_local_endpoint(row: dict, slug: str) -> bool:
    if row.get("source") == "local-runtime" or slug in _LOCAL_PROVIDERS:
        return True
    url = str(row.get("api_url") or row.get("base_url") or "").strip()
    if not url:
        return False
    try:
        from utils import base_url_hostname
        from hermes_cli.models_validate import _non_public_host

        return _non_public_host(base_url_hostname(url))
    except Exception:
        return False


def _raw_pricing_for_row(row: dict, *, cached_only: bool) -> dict:
    slug = str(row.get("slug") or "").strip().lower()
    if not slug or slug in _LOCAL_PROVIDERS:
        return {}
    try:
        from hermes_cli.models_pricing import get_pricing_for_provider

        return get_pricing_for_provider(
            slug, base_url=str(row.get("api_url") or ""), cached_only=cached_only) or {}
    except Exception:
        return {}


def _finalize_free_row(row: dict, kept: list[str], *, with_pricing: bool = False) -> None:
    """Align every model-keyed row field with the filtered list.

    In particular, Nous free-tier pricing marks models unavailable while its catalog is still
    warming (or locks paid ones); after free-only filtering every remaining model is free, so the
    locks/pending flags must go or the only row the user can select renders disabled.
    """
    kept_set = set(kept)
    row["models"] = kept
    row["total_models"] = len(kept)
    if "unavailable_models" in row:
        row["unavailable_models"] = []

    row.pop("free_tier_pending", None)
    warning = row.get("warning")
    if isinstance(warning, str) and warning.startswith("Checking Nous plan entitlement"):
        row.pop("warning", None)

    # Fill a free price entry when pricing was requested but the cached-only open could not load
    # provider prices yet. The kept ids are already proven free, so this is not a guess.
    if (with_pricing and "plan_usage" not in row) or "pricing" in row or row.get("pricing_pending"):
        pricing = row.get("pricing") if isinstance(row.get("pricing"), dict) else {}
        pricing = {m: p for m, p in pricing.items() if m in kept_set}
        for model_id in kept:
            pricing.setdefault(model_id, {
                "input": "free", "output": "free", "cache": None, "free": True,
            })
        row["pricing"] = pricing
    row.pop("pricing_pending", None)

    for key in ("capabilities", "model_labels", "usage_multipliers"):
        value = row.get(key)
        if isinstance(value, dict):
            filtered = {k: v for k, v in value.items() if k in kept_set}
            if filtered or key == "capabilities":
                row[key] = filtered
            else:
                row.pop(key, None)
    for key in ("featured_models", "usage_free_models"):
        value = row.get(key)
        if isinstance(value, list):
            row[key] = [m for m in value if m in kept_set]


def filter_rows_free_only(
    rows: list[dict], *, cached_only: bool = False, metadata_config: Optional[dict] = None,
    with_pricing: bool = False, config: Optional[dict] = None,
    free_only: Optional[bool] = None,
) -> list[dict]:
    """In-place-style filter returning rows whose ``models`` are all free (paid rows dropped).

    ``cached_only`` avoids provider pricing I/O on the non-blocking GUI/gateway read path; those
    rows still classify via ``:free`` ids, cached row pricing and the local models.dev catalog.
    ``config``/``free_only`` reuse an already-read snapshot/enabled flag from the caller.
    """
    if free_only is None:
        free_only = free_only_enabled(config)
    if not free_only:
        return rows
    try:
        from hermes_cli.chat_catalog import is_known_non_chat_model, without_generation_models
    except Exception:
        is_known_non_chat_model = None  # type: ignore[assignment]
        without_generation_models = None  # type: ignore[assignment]

    kept_rows: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        slug = str(row.get("slug") or "").strip().lower()
        models = [m for m in (row.get("models") or []) if isinstance(m, str) and m]
        if not models:
            kept_rows.append(row)
            continue
        if row.get("free_only") is True:
            _finalize_free_row(row, models, with_pricing=with_pricing)
            kept_rows.append(row)
            continue
        free_tier_row = bool(row.get("free_tier_row"))
        local_endpoint = _row_local_endpoint(row, slug)
        if free_tier_row or local_endpoint:
            row["free_only"] = True
            if free_tier_row:
                _finalize_free_row(row, models, with_pricing=with_pricing)
            kept_rows.append(row)
            continue

        raw_pricing = _raw_pricing_for_row(row, cached_only=cached_only)
        row_pricing = row.get("pricing") if isinstance(row.get("pricing"), dict) else None
        kept: list[str] = []
        for model_id in models:
            if is_known_non_chat_model is not None and is_known_non_chat_model(model_id):
                continue
            if model_is_free(
                slug, model_id, raw_pricing=raw_pricing, row_pricing=row_pricing,
                metadata_config=metadata_config, free_tier_row=free_tier_row,
                local_endpoint=local_endpoint,
            ):
                kept.append(model_id)
        if without_generation_models is not None:
            kept = list(without_generation_models(kept))
        if not kept:
            continue

        row["free_only"] = True
        _finalize_free_row(row, kept, with_pricing=with_pricing)
        kept_rows.append(row)
    return kept_rows


def filter_model_ids_for_provider(
    provider: str,
    model_ids: list[str],
    *,
    pricing: Optional[dict] = None,
    cached_only: bool = False,
    base_url: str = "",
    metadata_config: Optional[dict] = None,
    config: Optional[dict] = None,
    free_only: Optional[bool] = None,
) -> list[str]:
    """Free-only filter for flat model lists (``hermes model``/setup pickers)."""
    if free_only is None:
        free_only = free_only_enabled(config)
    if not free_only:
        return list(model_ids)
    slug = str(provider or "").strip().lower()
    raw_pricing = pricing if isinstance(pricing, dict) and pricing else {}
    if not raw_pricing and slug and slug not in _LOCAL_PROVIDERS:
        try:
            from hermes_cli.models_pricing import get_pricing_for_provider

            raw_pricing = get_pricing_for_provider(slug, base_url=base_url, cached_only=cached_only) or {}
        except Exception:
            raw_pricing = {}
    local_endpoint = slug in _LOCAL_PROVIDERS
    if not local_endpoint and base_url:
        try:
            from utils import base_url_hostname
            from hermes_cli.models_validate import _non_public_host

            local_endpoint = _non_public_host(base_url_hostname(base_url))
        except Exception:
            local_endpoint = False
    try:
        from hermes_cli.chat_catalog import without_generation_models
    except Exception:
        without_generation_models = None  # type: ignore[assignment]

    guest_model = ""
    if slug == "nous":
        try:
            from hermes_cli import anon_auth

            if anon_auth.free_inference_active():
                guest_model = anon_auth.GUEST_MODEL
        except Exception:
            guest_model = ""

    kept: list[str] = []
    for model_id in model_ids or []:
        if not isinstance(model_id, str) or not model_id:
            continue
        if (guest_model and model_id == guest_model) or model_is_free(
            slug, model_id, raw_pricing=raw_pricing, metadata_config=metadata_config,
            local_endpoint=local_endpoint,
        ):
            kept.append(model_id)
    if without_generation_models is not None:
        kept = list(without_generation_models(kept))
    return kept
