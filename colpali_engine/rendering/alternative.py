import math
import random
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .factory import validate_rendering_config
from .types import RendererPolicy


@dataclass(frozen=True)
class AlternativePolicySampler:
    policies: tuple[RendererPolicy, ...]
    weights: tuple[float, ...]

    def sample(self) -> RendererPolicy:
        return random.choices(self.policies, weights=self.weights, k=1)[0]


def _normalize_alternatives(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise ValueError("alternative rendering requires at least one policy")
    normalized: list[dict[str, Any]] = []
    names: set[str] = set()
    for index, entry in enumerate(value):
        if not isinstance(entry, dict):
            raise ValueError(f"alternative policy {index} must be a mapping")
        unknown = set(entry) - {"name", "weight", "rendering"}
        if unknown:
            raise ValueError(
                f"alternative policy {index} contains unknown fields: "
                f"{', '.join(sorted(unknown))}"
            )
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"alternative policy {index}.name must be non-empty")
        if name in names:
            raise ValueError(f"duplicate alternative policy name: {name}")
        names.add(name)
        weight = entry.get("weight", 1.0)
        if (
            not isinstance(weight, (int, float))
            or isinstance(weight, bool)
            or not math.isfinite(weight)
            or weight <= 0
        ):
            raise ValueError(f"alternative policy {name!r}.weight must be positive")
        rendering = entry.get("rendering")
        normalized.append(
            {
                "name": name,
                "weight": float(weight),
                "rendering": deepcopy(rendering),
            }
        )
    return normalized


def load_alternative_policy_configs(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as source:
        contents = yaml.safe_load(source) or {}
    if not isinstance(contents, dict):
        raise ValueError("alternative rendering config must be a mapping")
    unknown = set(contents) - {"alternatives"}
    if unknown:
        raise ValueError(
            "alternative rendering config contains unknown fields: "
            f"{', '.join(sorted(unknown))}"
        )
    return _normalize_alternatives(contents.get("alternatives"))


def build_alternative_policy_sampler(
    alternatives: object,
) -> AlternativePolicySampler:
    normalized = _normalize_alternatives(alternatives)
    policies: list[RendererPolicy] = []
    for entry in normalized:
        policy = validate_rendering_config(entry["rendering"])
        if policy is None:
            raise ValueError("alternative rendering policies must be enabled")
        policies.append(policy)
    return AlternativePolicySampler(
        policies=tuple(policies),
        weights=tuple(entry["weight"] for entry in normalized),
    )
