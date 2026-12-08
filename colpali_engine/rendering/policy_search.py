from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from itertools import product
from math import inf
from random import Random
from typing import Any, Callable, Literal, Mapping


GENES = (
    "min_width",
    "max_width",
    "font_size",
    "label_font_size",
    "line_leading",
    "padding",
    "gap",
    "font_family",
    "theme",
    "card_chrome",
    "text_aspect_threshold",
    "mixed_balance_threshold",
)


def _values(mapping: Mapping[str, Any], name: str, cast: Callable[[Any], Any]) -> tuple[Any, ...]:
    raw = mapping.get(name)
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError(f"search.space.{name} must be a non-empty list")
    return tuple(cast(value) for value in raw)


def _positive_int(value: Any) -> int:
    value = int(value)
    if value <= 0:
        raise ValueError("search integer values must be positive")
    return value


def _unit_interval(value: Any) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError("crossover_rate must be between 0 and 1")
    return value


def _choice(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("search choice values must be non-empty strings")
    return value.strip()


def _positive_float(value: Any) -> float:
    value = float(value)
    if value <= 0:
        raise ValueError("search numeric values must be positive")
    return value


@dataclass(frozen=True)
class SearchSpace:
    min_width: tuple[int, ...]
    max_width: tuple[int, ...]
    font_size: tuple[int, ...]
    label_font_size: tuple[int, ...]
    line_leading: tuple[int, ...]
    padding: tuple[int, ...]
    gap: tuple[int, ...]
    font_family: tuple[str, ...]
    theme: tuple[str, ...]
    card_chrome: tuple[str, ...]
    text_aspect_threshold: tuple[float, ...]
    mixed_balance_threshold: tuple[float, ...]

    @classmethod
    def from_dict(cls, mapping: Mapping[str, Any]) -> "SearchSpace":
        return cls(
            min_width=_values(mapping, "min_width", _positive_int),
            max_width=_values(mapping, "max_width", _positive_int),
            font_size=_values(mapping, "font_size", _positive_int),
            label_font_size=_values(mapping, "label_font_size", _positive_int),
            line_leading=_values(mapping, "line_leading", _positive_int),
            padding=_values(mapping, "padding", _positive_int),
            gap=_values(mapping, "gap", _positive_int),
            font_family=_values(mapping, "font_family", _choice),
            theme=_values(mapping, "theme", _choice),
            card_chrome=_values(mapping, "card_chrome", _choice),
            text_aspect_threshold=_values(mapping, "text_aspect_threshold", _positive_float),
            mixed_balance_threshold=_values(mapping, "mixed_balance_threshold", _positive_float),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_width": list(self.min_width),
            "max_width": list(self.max_width),
            "font_size": list(self.font_size),
            "label_font_size": list(self.label_font_size),
            "line_leading": list(self.line_leading),
            "padding": list(self.padding),
            "gap": list(self.gap),
            "font_family": list(self.font_family),
            "theme": list(self.theme),
            "card_chrome": list(self.card_chrome),
            "text_aspect_threshold": list(self.text_aspect_threshold),
            "mixed_balance_threshold": list(self.mixed_balance_threshold),
        }

    def values_for(self, gene: str) -> tuple[Any, ...]:
        return getattr(self, gene)

    def candidates(self) -> list["PolicyCandidate"]:
        candidates = [
            PolicyCandidate(False, *values)
            for values in product(*(self.values_for(gene) for gene in GENES))
        ]
        return [candidate for candidate in candidates if candidate.is_valid()]


@dataclass(frozen=True)
class PolicyCandidate:
    baseline: bool
    min_width: int
    max_width: int
    font_size: int
    label_font_size: int
    line_leading: int
    padding: int
    gap: int
    font_family: str
    theme: str
    card_chrome: str
    text_aspect_threshold: float
    mixed_balance_threshold: float

    def is_valid(self) -> bool:
        return 2 * self.padding < self.min_width <= self.max_width

    def gene_values(self) -> tuple[Any, ...]:
        return tuple(getattr(self, gene) for gene in GENES)

    def key(self) -> tuple[Any, ...]:
        return (self.baseline, *self.gene_values())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PixelStats:
    query_mean: float
    candidate_mean: float
    layout_counts: Mapping[str, int]

    @property
    def mean_rendered_pixels(self) -> float:
        return (self.query_mean + self.candidate_mean) / 2


@dataclass(frozen=True)
class BudgetConfig:
    metric: Literal["rendered_pixels"]
    max_mean_tokens: float = 1024
    pixels_per_token: float = 784

    @classmethod
    def from_dict(cls, mapping: Mapping[str, Any]) -> "BudgetConfig":
        if mapping.get("metric") != "rendered_pixels":
            raise ValueError("rendering_search.budget.metric must be 'rendered_pixels'")
        return cls(
            metric="rendered_pixels",
            max_mean_tokens=_positive_float(mapping.get("max_mean_tokens", 1024)),
            pixels_per_token=_positive_float(mapping.get("pixels_per_token", 784)),
        )

    @property
    def max_mean_rendered_pixels(self) -> float:
        return self.max_mean_tokens * self.pixels_per_token

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "max_mean_tokens": self.max_mean_tokens,
            "pixels_per_token": self.pixels_per_token,
        }


@dataclass(frozen=True)
class PolicyResult:
    candidate: PolicyCandidate
    generation: int
    pixels: PixelStats
    search_metric: float | None
    feasible: bool
    selection_metric: float | None = None
    search_subset_metrics: Mapping[str, float] = field(default_factory=dict)
    selection_subset_metrics: Mapping[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "candidate": self.candidate.to_dict(),
            "pixels": {
                "query_mean": self.pixels.query_mean,
                "candidate_mean": self.pixels.candidate_mean,
                "mean_rendered_pixels": self.pixels.mean_rendered_pixels,
                "layout_counts": dict(self.pixels.layout_counts),
            },
            "search_metric": self.search_metric,
            "selection_metric": self.selection_metric,
            "search_subset_metrics": dict(self.search_subset_metrics),
            "selection_subset_metrics": dict(self.selection_subset_metrics),
            "feasible": self.feasible,
        }


@dataclass(frozen=True)
class SearchConfig:
    seed: int
    population_size: int
    elite_size: int
    rounds: int
    selection_top_k: int
    crossover_rate: float
    budget: BudgetConfig
    space: SearchSpace

    @classmethod
    def from_dict(cls, mapping: Mapping[str, Any]) -> "SearchConfig":
        population_size = _positive_int(mapping["population_size"])
        elite_size = _positive_int(mapping["elite_size"])
        if elite_size > population_size:
            raise ValueError("elite_size must not exceed population_size")
        return cls(
            seed=int(mapping["seed"]),
            population_size=population_size,
            elite_size=elite_size,
            rounds=_positive_int(mapping["rounds"]),
            selection_top_k=_positive_int(mapping.get("selection_top_k", 5)),
            crossover_rate=_unit_interval(mapping.get("crossover_rate", 0.5)),
            budget=BudgetConfig.from_dict(mapping["budget"]),
            space=SearchSpace.from_dict(mapping["space"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "population_size": self.population_size,
            "elite_size": self.elite_size,
            "rounds": self.rounds,
            "selection_top_k": self.selection_top_k,
            "crossover_rate": self.crossover_rate,
            "budget": self.budget.to_dict(),
            "space": self.space.to_dict(),
        }


def mutate_candidate(
    candidate: PolicyCandidate,
    space: SearchSpace,
    random: Random,
) -> PolicyCandidate:
    if candidate.baseline:
        raise ValueError("the baseline policy cannot be mutated")
    mutable = [gene for gene in GENES if len(space.values_for(gene)) > 1]
    if not mutable:
        raise ValueError("the search space has no mutable genes")
    gene = random.choice(mutable)
    options = space.values_for(gene)
    index = options.index(getattr(candidate, gene))
    neighbors = options[max(0, index - 1) : index] + options[index + 1 : index + 2]
    children = [replace(candidate, **{gene: value}) for value in neighbors]
    valid = [child for child in children if child.is_valid()]
    return random.choice(valid) if valid else candidate


def macro_average(subset_metrics: Mapping[str, float]) -> float:
    if not subset_metrics:
        raise ValueError("policy evaluation returned no subset metrics")
    return sum(subset_metrics.values()) / len(subset_metrics)


def crossover_candidates(
    first: PolicyCandidate,
    second: PolicyCandidate,
    random: Random,
) -> PolicyCandidate:
    """Combine two parents by taking each gene from one of them at random."""
    if first.baseline or second.baseline:
        raise ValueError("the baseline policy cannot be crossed over")
    genes = {
        gene: getattr(random.choice((first, second)), gene) for gene in GENES
    }
    child = replace(first, **genes)
    return child if child.is_valid() else first


def _baseline_candidate(space: SearchSpace) -> PolicyCandidate:
    return PolicyCandidate(True, *(space.values_for(gene)[0] for gene in GENES))


def _rank_key(result: PolicyResult) -> tuple[Any, ...]:
    return (
        not result.feasible,
        -(result.search_metric if result.search_metric is not None else -inf),
        result.pixels.mean_rendered_pixels,
    )


def evolutionary_search(
    config: SearchConfig,
    evaluate: Callable[[PolicyCandidate], tuple[PixelStats, Mapping[str, float]]],
    on_result: Callable[[PolicyResult], None] | None = None,
    existing_results: Mapping[tuple[Any, ...], PolicyResult] | None = None,
    on_generation: Callable[[int, list[PolicyCandidate]], None] | None = None,
) -> list[PolicyResult]:
    random = Random(config.seed)
    dynamic_candidates = config.space.candidates()
    if config.population_size > len(dynamic_candidates) + 1:
        raise ValueError("population_size exceeds the number of distinct candidates")

    population = [_baseline_candidate(config.space)]
    population.extend(random.sample(dynamic_candidates, config.population_size - 1))
    previous = dict(existing_results or {})
    evaluated: dict[tuple[Any, ...], PolicyResult] = {}
    results: list[PolicyResult] = []

    for generation in range(config.rounds):
        if on_generation is not None:
            pending = [
                candidate for candidate in population if candidate.key() not in evaluated
            ]
            on_generation(generation, pending)
        for candidate in population:
            if candidate.key() in evaluated:
                continue
            if candidate.key() in previous:
                result = previous[candidate.key()]
                evaluated[candidate.key()] = result
                results.append(result)
                continue
            pixels, subset_metrics = evaluate(candidate)
            feasible = pixels.mean_rendered_pixels <= config.budget.max_mean_rendered_pixels
            result = PolicyResult(
                candidate=candidate,
                generation=generation,
                pixels=pixels,
                search_metric=macro_average(subset_metrics) if feasible else None,
                feasible=feasible,
                search_subset_metrics=dict(subset_metrics),
            )
            evaluated[candidate.key()] = result
            results.append(result)
            if on_result is not None:
                on_result(result)

        if generation + 1 == config.rounds:
            break

        ranked = sorted(
            (evaluated[candidate.key()] for candidate in population),
            key=_rank_key,
        )
        elites = [result.candidate for result in ranked[: config.elite_size]]
        population = list(elites)
        has_mutable_gene = any(
            len(config.space.values_for(gene)) > 1 for gene in GENES
        )
        mutable_elites = (
            [candidate for candidate in elites if not candidate.baseline]
            if has_mutable_gene
            else []
        )
        attempts = 0
        while len(population) < config.population_size and mutable_elites:
            attempts += 1
            if len(mutable_elites) > 1 and random.random() < config.crossover_rate:
                first, second = random.sample(mutable_elites, 2)
                child = crossover_candidates(first, second, random)
            else:
                child = mutate_candidate(
                    random.choice(mutable_elites), config.space, random
                )
            if child.key() not in evaluated and child not in population:
                population.append(child)
            if attempts >= config.population_size * 50:
                break

        if len(population) < config.population_size:
            unseen = [
                candidate
                for candidate in dynamic_candidates
                if candidate.key() not in evaluated and candidate not in population
            ]
            count = min(len(unseen), config.population_size - len(population))
            population.extend(random.sample(unseen, count))

    return results
