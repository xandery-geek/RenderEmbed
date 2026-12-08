from __future__ import annotations

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import DatasetDict, load_dataset, load_from_disk

from vidore_benchmark.evaluation.vidore_evaluators import MMEBEvaluator, ViDoReEvaluatorBEIR, ViDoReEvaluatorQA
from vidore_benchmark.retrievers.registry_utils import load_vision_retriever_from_registry


Metrics = dict[str, Any]
MetricsFile = dict[str, Any]
QUERY_GROUP_METRICS_KEY = "query_group_metrics"

# The `-v3` in directory names like `MMEB-eval-DocVQA-beir-v3`.
MMEB_VERSION = "v3"

DEFAULT_EVAL_CONFIG: dict[str, Any] = {
    # Everything else in `model` comes from the training config; only these two are runtime
    # choices a benchmark config may override.
    "model": {
        "device": "auto",
        "num_workers": 4,
    },
    "processor": {},
    "dataset": {
        "format": "qa",
        # qa format only; beir/mmeb datasets carry their own corpus/queries/qrels splits.
        "split": "test",
        # mmeb format only.
        "path": None,
        "subsets": None,
        # Root that image columns' relative paths resolve against.
        "image_root": None,
        "query_text_column": "query_txt",
        "query_img_column": "query_img",
        "passage_text_column": "txt",
        "passage_img_column": "img",
        "query_id_column": "query-id",
        "corpus_id_column": "corpus-id",
        "query_local_did_column": "local-did",
        "score_column": "score",
        "tgt_modalities": None,
    },
    "eval": {
        "batch_query": 4,
        "batch_passage": 4,
        "batch_score": 4,
        "anchor_budget_pairs": None,
        "anchor_selection": "uniform",
        "output_dir": "outputs/eval/renderqwen25",
        "metrics_filename": "metrics.json",
        "rewrite": False,
        "prune_metrics": False,
        "average_metrics": [],
        "torch_threads": 8,
        # Directory to dump per-dataset top-k retrieval results for error analysis (mmeb only).
        "vis_output_dir": None,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_yaml_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    if not isinstance(config, dict):
        raise ValueError(f"YAML config must be a mapping: {path}")
    return config


def _infer_model_class(training_config: dict[str, Any]) -> str:
    model_config = training_config.get("model", {})
    if not isinstance(model_config, dict):
        raise ValueError("training_config.yaml must contain a `model` mapping.")
    if model_config.get("model_class"):
        return str(model_config["model_class"])
    return "renderqwen2_5"


def _build_model_config_from_training_config(
    training_config: dict[str, Any],
    training_dir: str | Path,
    adapter_path: str | Path | None = None,
) -> dict[str, Any]:
    train_model_config = training_config.get("model", {})
    if not isinstance(train_model_config, dict):
        raise ValueError("training_config.yaml must contain a `model` mapping.")

    return {
        **train_model_config,
        "model_class": _infer_model_class(training_config),
        "pretrained_model_name_or_path": None,
        "adapter_path": str(adapter_path or training_dir),
        "processor_name_or_path": str(training_dir),
        "device": DEFAULT_EVAL_CONFIG["model"]["device"],
        "num_workers": DEFAULT_EVAL_CONFIG["model"]["num_workers"],
    }


def _build_processor_config_from_training_config(training_config: dict[str, Any]) -> dict[str, Any]:
    processor_config = training_config.get("processor") or {}
    if not isinstance(processor_config, dict):
        raise ValueError("training_config.yaml `processor` must be a mapping when provided.")
    return {key: value for key, value in processor_config.items() if value is not None}


def load_eval_config_from_training_dir(
    benchmark_config_path: str | Path,
    training_dir: str | Path,
    adapter_path: str | Path | None = None,
) -> dict[str, Any]:
    benchmark_config = _load_yaml_config(benchmark_config_path)
    training_dir = Path(training_dir)
    training_config_path = training_dir / "training_config.yaml"
    if not training_config_path.is_file():
        raise FileNotFoundError(f"Training config not found: {training_config_path}")

    training_config = _load_yaml_config(training_config_path)
    config = _deep_merge(DEFAULT_EVAL_CONFIG, benchmark_config)
    model_overrides = benchmark_config.get("model", {}) or {}
    if not isinstance(model_overrides, dict):
        raise ValueError("Benchmark config `model` must be a mapping when provided.")
    runtime_model_overrides = {
        key: value for key, value in model_overrides.items() if key in {"device", "num_workers"}
    }

    config["model"] = _deep_merge(
        _build_model_config_from_training_config(training_config, training_dir, adapter_path),
        runtime_model_overrides,
    )
    config["processor"] = _deep_merge(
        _build_processor_config_from_training_config(training_config),
        benchmark_config.get("processor") or {},
    )
    config["rendering"] = training_config.get("rendering")
    output_dir = Path("outputs/eval") / training_dir.name
    if adapter_path is not None and Path(adapter_path) != training_dir:
        output_dir /= Path(adapter_path).name
    config["eval"]["output_dir"] = str(output_dir)

    if not config["dataset"]["subsets"]:
        raise ValueError("`dataset.subsets` must list the datasets to evaluate.")
    return config


def load_eval_config_for_encoder(benchmark_config_path: str | Path, encoder_name: str) -> dict[str, Any]:
    from encoder.registry import get_encoder_spec

    get_encoder_spec(encoder_name)
    benchmark_config = _load_yaml_config(benchmark_config_path)
    config = _deep_merge(DEFAULT_EVAL_CONFIG, benchmark_config)
    model_overrides = benchmark_config.get("model", {}) or {}
    if not isinstance(model_overrides, dict):
        raise ValueError("Benchmark config `model` must be a mapping when provided.")

    config["model"] = {
        "model_class": "external_encoder",
        "encoder_name": encoder_name,
        "device": model_overrides.get("device", DEFAULT_EVAL_CONFIG["model"]["device"]),
        "num_workers": model_overrides.get("num_workers", DEFAULT_EVAL_CONFIG["model"]["num_workers"]),
    }
    for field in ("model_path", "encoder_batch_size", "encoder_kwargs"):
        if field in model_overrides:
            config["model"][field] = model_overrides[field]
    # Baseline encoders take different instruction arguments, so one benchmark config can carry
    # a block per encoder; the selected encoder's block wins over any shared `encoder_kwargs`.
    per_encoder = model_overrides.get("encoder_kwargs_by_encoder") or {}
    if not isinstance(per_encoder, dict):
        raise ValueError("Benchmark config `model.encoder_kwargs_by_encoder` must be a mapping.")
    if encoder_name in per_encoder:
        config["model"]["encoder_kwargs"] = {
            **(config["model"].get("encoder_kwargs") or {}),
            **per_encoder[encoder_name],
        }
    if "device_map" in model_overrides:
        config["model"]["device_map"] = model_overrides["device_map"]
    config["eval"]["output_dir"] = str(Path("outputs/eval/baselines") / encoder_name)

    if not config["dataset"]["subsets"]:
        raise ValueError("`dataset.subsets` must list the datasets to evaluate.")
    return config


def _normalize_dataset_name(dataset_format: str, dataset_name: str) -> str:
    if dataset_format != "mmeb":
        return dataset_name
    return (
        dataset_name.removesuffix(f"-{MMEB_VERSION}")
        if dataset_name.startswith("MMEB-eval-")
        else f"MMEB-eval-{dataset_name}-beir"
    )


def _resolve_dataset_specs(dataset_config: dict[str, Any]) -> list[dict[str, Any]]:
    dataset_format = dataset_config["format"]
    specs = []
    result_keys = set()

    for subset in dataset_config["subsets"]:
        if isinstance(subset, str):
            dataset_name = _normalize_dataset_name(dataset_format, subset)
            spec = {"name": dataset_name, "key": dataset_name, "query_groups": {}}
        elif isinstance(subset, dict):
            if not subset.get("name"):
                raise ValueError("Each dataset subset mapping must contain a non-empty name.")
            dataset_name = _normalize_dataset_name(
                dataset_format, str(subset["name"])
            )
            query_groups = subset.get("query_groups") or {}
            if not isinstance(query_groups, dict):
                raise ValueError("query_groups must map query values to result keys.")
            spec = {
                "name": dataset_name,
                "key": str(subset.get("key") or dataset_name),
                "query_groups": {
                    str(group_value): str(result_key)
                    for group_value, result_key in query_groups.items()
                },
            }
        else:
            raise ValueError("Each dataset subset must be a string or mapping.")

        spec_result_keys = [spec["key"], *spec["query_groups"].values()]
        duplicate_keys = {
            key for key in spec_result_keys if spec_result_keys.count(key) > 1
        }
        duplicate_keys.update(result_keys.intersection(spec_result_keys))
        if duplicate_keys:
            raise ValueError(f"Duplicate dataset result keys: {sorted(duplicate_keys)}")
        invalid_keys = {
            key
            for key in spec_result_keys
            if not key.strip()
            or key.startswith("avg_")
            or key == QUERY_GROUP_METRICS_KEY
        }
        if invalid_keys:
            raise ValueError(f"Invalid dataset result keys: {sorted(invalid_keys)}")
        result_keys.update(spec_result_keys)
        specs.append(spec)

    return specs


def _validate_beir_dataset(dataset, dataset_format: str):
    if not isinstance(dataset, DatasetDict):
        raise ValueError(f"{dataset_format.upper()} evaluation expects a DatasetDict with corpus, queries, and qrels subsets.")
    missing = {"corpus", "queries", "qrels"} - set(dataset.keys())
    if missing:
        raise ValueError(f"{dataset_format.upper()} evaluation dataset is missing subsets: {sorted(missing)}")
    return dataset


def _mmeb_dataset_disk_path(dataset_config: dict[str, Any], dataset_name: str) -> str:
    base_path = dataset_config.get("path")
    if not base_path:
        raise ValueError("mmeb evaluation needs a local dataset directory: set `dataset.path` in the benchmark config.")
    suffix = f"-{MMEB_VERSION}"
    path_name = dataset_name if dataset_name.endswith(suffix) else f"{dataset_name}{suffix}"
    return str(Path(base_path) / path_name)


def _load_eval_dataset(dataset_config: dict[str, Any], dataset_name: str):
    dataset_format = dataset_config["format"]

    if dataset_format == "qa":
        return load_dataset(dataset_name, split=dataset_config.get("split"))

    if dataset_format == "beir":
        if not dataset_config.get("beir_configs", False):
            return _validate_beir_dataset(
                load_dataset(dataset_name),
                dataset_format,
            )

        split = dataset_config.get("split") or "test"
        dataset = DatasetDict(
            {
                config_name: load_dataset(
                    dataset_name,
                    name=config_name,
                    split=split,
                )
                for config_name in ("corpus", "queries", "qrels")
            }
        )
        return _validate_beir_dataset(dataset, dataset_format)

    if dataset_format == "mmeb":
        # mmeb-eval-beir ships as `save_to_disk` directories, not as a Hub dataset.
        dataset = load_from_disk(_mmeb_dataset_disk_path(dataset_config, dataset_name))
        return _validate_beir_dataset(dataset, dataset_format)

    raise ValueError(f"Unsupported dataset.format: {dataset_format}")


def _build_evaluator(retriever, dataset_config: dict[str, Any], eval_config: dict[str, Any], dataset_name: str):
    """Returns the evaluator for `dataset.format`, plus the kwargs only it takes."""
    dataset_format = dataset_config["format"]
    if dataset_format == "qa":
        return ViDoReEvaluatorQA(retriever), {}
    if dataset_format == "beir":
        return ViDoReEvaluatorBEIR(retriever), {}
    if dataset_format == "mmeb":
        column_keys = (
            "corpus_id_column",
            "query_id_column",
            "query_local_did_column",
            "score_column",
            "query_text_column",
            "query_img_column",
            "passage_text_column",
            "passage_img_column",
        )
        evaluator = MMEBEvaluator(
            retriever,
            **{key: dataset_config.get(key) for key in column_keys},
            tgt_modalities=dataset_config.get("tgt_modalities"),
            image_root=dataset_config.get("image_root"),
            vis_output_dir=eval_config.get("vis_output_dir"),
        )
        return evaluator, {"test_name": dataset_name}
    raise ValueError(f"Unsupported dataset.format: {dataset_format}")


def _evaluate_dataset(
    retriever,
    dataset_config: dict[str, Any],
    eval_config: dict[str, Any],
    dataset_name: str,
    query_group_values: list[str] | None = None,
) -> Metrics:
    dataset = _load_eval_dataset(dataset_config, dataset_name=dataset_name)
    evaluator, extra_kwargs = _build_evaluator(
        retriever, dataset_config, eval_config, dataset_name
    )
    if query_group_values:
        extra_kwargs["query_group_column"] = dataset_config.get(
            "query_group_column", "language"
        )
        extra_kwargs["query_group_values"] = query_group_values
    anchor_budget_pairs = eval_config.get("anchor_budget_pairs")
    if anchor_budget_pairs is not None:
        extra_kwargs["anchor_budget_pairs"] = anchor_budget_pairs
        extra_kwargs["anchor_selection"] = eval_config.get(
            "anchor_selection", "uniform"
        )
    return evaluator.evaluate_dataset(
        ds=dataset,
        batch_query=eval_config["batch_query"],
        batch_passage=eval_config["batch_passage"],
        batch_score=eval_config["batch_score"],
        **extra_kwargs,
    )


def _load_retriever(config: dict[str, Any]):
    model_config = dict(config["model"])
    model_class = model_config.pop("model_class")
    if model_class != "external_encoder":
        model_config["processor_config"] = config.get("processor") or {}
    model_config["rendering_config"] = config.get("rendering")
    return load_vision_retriever_from_registry(
        model_class=model_class,
        **model_config,
    )


def _dataset_result_keys(dataset_specs: list[dict[str, Any]]) -> list[str]:
    return [
        result_key
        for spec in dataset_specs
        for result_key in (spec["key"], *spec["query_groups"].values())
    ]


def _shard_dataset_specs(
    dataset_specs: list[dict[str, Any]], rank: int, world_size: int
) -> list[dict[str, Any]]:
    return dataset_specs[rank::world_size]


def _rank_metrics_path(metrics_path: Path, rank: int) -> Path:
    return metrics_path.with_name(
        f"{metrics_path.stem}.rank{rank}{metrics_path.suffix}"
    )


def _rank_metrics_paths(metrics_path: Path) -> list[Path]:
    return sorted(
        metrics_path.parent.glob(
            f"{metrics_path.stem}.rank*{metrics_path.suffix}"
        )
    )


def _clear_rank_metrics(metrics_path: Path) -> None:
    for rank_path in _rank_metrics_paths(metrics_path):
        rank_path.unlink()


def _merge_rank_metrics(metrics_path: Path) -> None:
    rank_paths = _rank_metrics_paths(metrics_path)
    if not rank_paths:
        return

    merged_metrics = _load_existing_metrics(metrics_path)
    for rank_path in rank_paths:
        merged_metrics.update(_load_existing_metrics(rank_path))
    _write_metrics(metrics_path, merged_metrics)
    for rank_path in rank_paths:
        rank_path.unlink()


def _write_metrics(metrics_path: Path, metrics: MetricsFile) -> None:
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(metrics, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _prune_metrics_file(
    metrics_path: Path,
    dataset_result_keys: list[str],
    average_metrics: list[str],
) -> None:
    existing_metrics = _load_existing_metrics(metrics_path)
    allowed_keys = set(dataset_result_keys)
    average_keys = {f"avg_{metric_name}" for metric_name in average_metrics}
    allowed_keys.update(average_keys)
    retained_metrics = {
        key: value
        for key, value in existing_metrics.items()
        if key in allowed_keys
    }
    if not all(key in retained_metrics for key in dataset_result_keys):
        for average_key in average_keys:
            retained_metrics.pop(average_key, None)
    if retained_metrics != existing_metrics:
        _write_metrics(metrics_path, retained_metrics)


def _save_average_metrics(
    metrics_path: Path,
    dataset_result_keys: list[str],
    average_metrics: list[str],
) -> None:
    if not average_metrics:
        return
    saved_metrics = _load_existing_metrics(metrics_path)
    if not all(key in saved_metrics for key in dataset_result_keys):
        return

    averages = {}
    for metric_name in average_metrics:
        try:
            metric_values = [
                saved_metrics[dataset_key][metric_name]
                for dataset_key in dataset_result_keys
            ]
        except (KeyError, TypeError) as error:
            raise ValueError(
                f"Cannot average {metric_name!r}; it is missing from a dataset result."
            ) from error
        averages[f"avg_{metric_name}"] = sum(metric_values) / len(metric_values)
    save_metrics(
        metrics=averages,
        output_dir=metrics_path.parent,
        filename=metrics_path.name,
    )


def _pending_dataset_specs(
    dataset_specs: list[dict[str, Any]], metrics_path: Path
) -> list[dict[str, Any]]:
    existing_metrics = _load_existing_metrics(metrics_path)
    return [
        dataset_spec
        for dataset_spec in dataset_specs
        if not all(
            key in existing_metrics
            for key in (
                dataset_spec["key"],
                *dataset_spec["query_groups"].values(),
            )
        )
    ]


def _evaluate_dataset_specs(
    config: dict[str, Any],
    dataset_specs: list[dict[str, Any]],
    metrics_path: Path,
    rank: int | None = None,
) -> None:
    retriever = None
    prefix = f"[rank {rank}] " if rank is not None else ""

    for i, dataset_spec in enumerate(dataset_specs):
        existing_metrics = _load_existing_metrics(metrics_path)
        spec_result_keys = [
            dataset_spec["key"],
            *dataset_spec["query_groups"].values(),
        ]
        if all(key in existing_metrics for key in spec_result_keys):
            print(
                f"{prefix}Skipping {dataset_spec['name']}; metrics already exist in {metrics_path}"
            )
            continue

        if retriever is None:
            retriever = _load_retriever(config)

        dataset_name = dataset_spec["name"]
        print(
            f"{prefix}Evaluating {dataset_name} ({i + 1}/{len(dataset_specs)})..."
        )
        metrics = _evaluate_dataset(
            retriever=retriever,
            dataset_config=config["dataset"],
            eval_config=config["eval"],
            dataset_name=dataset_name,
            query_group_values=(
                list(dataset_spec["query_groups"])
                if dataset_spec["query_groups"]
                else None
            ),
        )
        query_group_metrics = metrics.pop(QUERY_GROUP_METRICS_KEY, {})
        dataset_metrics = {dataset_spec["key"]: metrics}
        for group_value, result_key in dataset_spec["query_groups"].items():
            if group_value not in query_group_metrics:
                raise ValueError(
                    f"Missing query group metrics for {group_value!r} in {dataset_name}."
                )
            dataset_metrics[result_key] = query_group_metrics[group_value]

        save_metrics(
            metrics=dataset_metrics,
            output_dir=metrics_path.parent,
            filename=metrics_path.name,
        )
        print(f"{prefix}Saved metrics for {dataset_name} to {metrics_path}")


def evaluate_and_save_from_config(config: dict[str, Any]) -> Path:
    # Workers inherit this across fork; setting it inside a child can deadlock.
    torch_threads = config["eval"].get("torch_threads")
    if torch_threads:
        torch.set_num_threads(int(torch_threads))

    metrics_path = Path(config["eval"]["output_dir"]) / config["eval"]["metrics_filename"]
    rewrite = bool(config["eval"].get("rewrite", False))
    average_metrics = [
        str(metric_name)
        for metric_name in config["eval"].get("average_metrics", [])
    ]

    dataset_specs = _resolve_dataset_specs(config["dataset"])
    result_keys = _dataset_result_keys(dataset_specs)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    if world_size == 1:
        if rewrite:
            _write_metrics(metrics_path, {})
            _clear_rank_metrics(metrics_path)
        else:
            _merge_rank_metrics(metrics_path)
        if config["eval"].get("prune_metrics", False):
            _prune_metrics_file(metrics_path, result_keys, average_metrics)
        _evaluate_dataset_specs(config, dataset_specs, metrics_path)
        _save_average_metrics(metrics_path, result_keys, average_metrics)
        return metrics_path

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    torch.distributed.init_process_group(
        backend="nccl",
        timeout=timedelta(hours=6),
    )
    try:
        config["model"]["device"] = f"cuda:{local_rank}"
        pending_payload: list[list[dict[str, Any]] | None] = [None]
        if rank == 0:
            if rewrite:
                _write_metrics(metrics_path, {})
                _clear_rank_metrics(metrics_path)
            else:
                _merge_rank_metrics(metrics_path)
            if config["eval"].get("prune_metrics", False):
                _prune_metrics_file(metrics_path, result_keys, average_metrics)
            pending_payload[0] = _pending_dataset_specs(dataset_specs, metrics_path)

        torch.distributed.broadcast_object_list(pending_payload, src=0)
        pending_specs = pending_payload[0]
        if pending_specs is None:
            raise RuntimeError("Rank 0 did not broadcast pending dataset specs")

        rank_specs = _shard_dataset_specs(pending_specs, rank, world_size)
        rank_metrics_path = _rank_metrics_path(metrics_path, rank)
        _evaluate_dataset_specs(
            config,
            rank_specs,
            rank_metrics_path,
            rank=rank,
        )

        torch.distributed.barrier()
        if rank == 0:
            _merge_rank_metrics(metrics_path)
            _save_average_metrics(metrics_path, result_keys, average_metrics)
        torch.distributed.barrier()
        return metrics_path
    finally:
        torch.distributed.destroy_process_group()


def _load_existing_metrics(metrics_path: Path) -> dict[str, Any]:
    if not metrics_path.exists():
        return {}

    content = metrics_path.read_text(encoding="utf-8").strip()
    if not content:
        return {}

    loaded_metrics = json.loads(content)
    if not isinstance(loaded_metrics, dict):
        raise ValueError(f"Existing metrics file must contain a JSON object: {metrics_path}")
    return loaded_metrics


def save_metrics(metrics: MetricsFile, output_dir: str | Path, filename: str) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    metrics_path = output_path / filename

    merged_metrics = _load_existing_metrics(metrics_path)
    merged_metrics.update(metrics)
    _write_metrics(metrics_path, merged_metrics)
    return metrics_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a registered vision retriever on ViDoRe-style datasets.")
    parser.add_argument("benchmark_config", nargs="?", type=Path, help="Benchmark YAML config.")
    parser.add_argument("training_dir", nargs="?", type=Path, help="Training output directory containing training_config.yaml.")
    parser.add_argument(
        "--adapter-path",
        type=Path,
        help="LoRA adapter directory; may point to an intermediate checkpoint.",
    )
    parser.add_argument("--encoder", help="Evaluate a baseline from encoder.registry.")
    parser.add_argument(
        "--device-map",
        choices=["auto", "balanced", "balanced_low_0", "sequential"],
        help="Shard a baseline model across the visible GPUs.",
    )
    parser.add_argument(
        "--rendering-config",
        type=Path,
        help="YAML holding a `rendering` mapping that replaces the benchmark config's own.",
    )
    parser.add_argument("--output-dir", type=Path, help="Override eval.output_dir.")
    parser.add_argument("--rewrite", action="store_true", help="Re-evaluate datasets that already exist in metrics.json.")
    args = parser.parse_args()

    if args.benchmark_config is None:
        parser.error("provide <benchmark_config>")
    if args.adapter_path is not None and args.encoder is not None:
        parser.error("--adapter-path cannot be used with --encoder")
    if args.device_map is not None and args.encoder is None:
        parser.error("--device-map requires --encoder")
    if args.device_map is not None and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        parser.error("--device-map cannot be used with torchrun dataset parallelism")
    if args.encoder is not None:
        if args.training_dir is not None:
            parser.error("training_dir and --encoder are mutually exclusive")
        config = load_eval_config_for_encoder(args.benchmark_config, args.encoder)
        if args.device_map is not None:
            config["model"]["device_map"] = args.device_map
    else:
        if args.training_dir is None:
            parser.error("provide <training_dir> or --encoder <name>")
        config = load_eval_config_from_training_dir(
            args.benchmark_config,
            args.training_dir,
            adapter_path=args.adapter_path,
        )

    if args.rendering_config is not None:
        rendering = _load_yaml_config(args.rendering_config).get("rendering")
        if not isinstance(rendering, dict):
            parser.error(f"{args.rendering_config} must contain a `rendering` mapping")
        config["rendering"] = rendering
    if args.output_dir is not None:
        config["eval"]["output_dir"] = str(args.output_dir)
    if args.rewrite:
        config["eval"]["rewrite"] = True
    metrics_path = evaluate_and_save_from_config(config)
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
