"""Comparison views only. Never change the pinned checkpoint or its input JSON."""
from dataclasses import asdict, fields
import json

from wearusfm.model.fm import FMConfig

_OPTIONAL_FLAGS = ("temporal_delta", "spatial_mixing")


def model_fields(raw: dict) -> dict:
    """Match config_to_dict: an absent flag and literal False encode the same model."""
    if not isinstance(raw, dict):
        raise ValueError("invalid model")
    result = raw.copy()
    for flag in _OPTIONAL_FLAGS:
        if type(result.get(flag, False)) is not bool:
            raise ValueError(f"non-boolean {flag}")
        if result.get(flag) is False:
            del result[flag]
    return result


def full_model_schema(raw: dict) -> bool:
    """Other defaults, missing keys and extra fields remain the caller's responsibility."""
    return set(model_fields(raw)).union(_OPTIONAL_FLAGS) == {f.name for f in fields(FMConfig)}


def loaded_model_fields(cfg: FMConfig) -> dict:
    # JSON turns spectral_branches into a list, just as in the saved recipes.
    return model_fields(json.loads(json.dumps(asdict(cfg))))


def recipe_fields(raw: dict) -> dict:
    if "model" not in raw:
        return raw
    return {**raw, "model": model_fields(raw["model"])}
