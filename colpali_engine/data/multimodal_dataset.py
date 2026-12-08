from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import yaml
from datasets import load_dataset
from torch.utils.data import ConcatDataset, Dataset

from colpali_engine.utils.mm_utils import clean_text


MMEB_TRAIN_SUBSETS = [
    "A-OKVQA",
    "CIRR",
    "ChartQA",
    "DocVQA",
    "HatefulMemes",
    "ImageNet_1K",
    "InfographicsVQA",
    "MSCOCO",
    "MSCOCO_i2t",
    "MSCOCO_t2i",
    "N24News",
    "NIGHTS",
    "OK-VQA",
    "SUN397",
    "VOC2007",
    "VisDial",
    "Visual7W",
    "VisualNews_i2t",
    "VisualNews_t2i",
    "WebQA",
]

# MMEB core subsets plus the extra document/VQA and long-form retrieval subsets used by the
# MoCa / MetaEmbed heterogeneous contrastive learning data mix (see moca-embed/MoCa-CL-Pairs).
MOCA_TRAIN_SUBSETS = MMEB_TRAIN_SUBSETS + [
    "ArxivQA",
    "InfoSeek_it2it",
    "InfoSeek_it2t",
    "TAT-DQA",
    "tevatron_colpali",
    "visrag_ind",
]


@dataclass(frozen=True)
class SourceMetadata:
    source_format: str
    dataset_name: str | None = None
    subset: str | None = None
    image_root: str | None = None


class MultimodalRetrievalDataset(Dataset):
    def __init__(
        self,
        data: Sequence[dict[str, Any]],
        source_format: str,
        dataset_name: str | None = None,
        subset: str | None = None,
        image_root: str | Path | None = None,
    ):
        self.data = data
        self.metadata = SourceMetadata(
            source_format=source_format,
            dataset_name=dataset_name,
            subset=subset,
            image_root=str(image_root) if image_root is not None else None,
        )

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = dict(self.data[idx])
        sample["__source_format__"] = self.metadata.source_format
        sample["__image_root__"] = self.metadata.image_root
        sample["__dataset_name__"] = self.metadata.dataset_name
        sample["__subset__"] = self.metadata.subset
        sample["__row_index__"] = idx
        return sample

    def take(self, n: int) -> "MultimodalRetrievalDataset":
        if hasattr(self.data, "select"):
            data = self.data.select(range(min(n, len(self.data))))
        else:
            data = list(self.data[:n])
        return self.__class__(
            data,
            source_format=self.metadata.source_format,
            dataset_name=self.metadata.dataset_name,
            subset=self.metadata.subset,
            image_root=self.metadata.image_root,
        )


def _as_list(value: Any | None) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _limited(data: Sequence[dict[str, Any]], limit: int | None) -> Sequence[dict[str, Any]]:
    if limit is None:
        return data
    limit = min(int(limit), len(data))
    if hasattr(data, "select"):
        return data.select(range(limit))
    return list(data[:limit])


def _split_tail_eval(data: Sequence[dict[str, Any]], eval_size: int) -> tuple[Sequence[dict[str, Any]], Sequence[dict[str, Any]] | None]:
    eval_size = int(eval_size or 0)
    if eval_size <= 0 or len(data) <= eval_size:
        return data, None
    split_at = len(data) - eval_size
    if hasattr(data, "select"):
        return data.select(range(split_at)), data.select(range(split_at, len(data)))
    return list(data[:split_at]), list(data[split_at:])


def _is_trainable_pair(row: dict[str, Any]) -> bool:
    """A retrieval pair needs a query and a positive, each carrying text or an image."""
    has_query = clean_text(row.get("qry")) is not None or bool(row.get("qry_image_path"))
    has_positive = clean_text(row.get("pos_text")) is not None or bool(row.get("pos_image_path"))
    return has_query and has_positive


def _drop_untrainable_pairs(data: Sequence[dict[str, Any]], subset: str) -> Sequence[dict[str, Any]]:
    if hasattr(data, "filter"):
        kept = data.filter(_is_trainable_pair)
    else:
        kept = [row for row in data if _is_trainable_pair(row)]
    dropped = len(data) - len(kept)
    if dropped:
        print(f"{subset}: dropped {dropped} of {len(data)} rows without both a query and a positive")
    return kept


def _load_ratios_file(path: str | Path) -> dict[str, dict[str, Any]]:
    """Loads a `{subset: {weight, num_samples}}` data-mix file, e.g. MetaEmbed/MoCa's
    `moca_data_ratios_*.yaml` (see scripts/configs/qwen2_5/moca_data_ratios_nommE5.yaml)."""
    with Path(path).open("r", encoding="utf-8") as f:
        ratios = yaml.safe_load(f) or {}
    if not isinstance(ratios, dict):
        raise ValueError(f"data ratios file must be a mapping of subset -> {{weight, num_samples}}: {path}")
    return ratios


def _source_subset_specs(source: dict[str, Any]) -> list[tuple[str, float, int | None]]:
    """Returns (subset, weight, num_samples) triples for an mmeb-format source."""
    ratios_file = source.get("ratios_file")
    if ratios_file is not None:
        ratios = _load_ratios_file(ratios_file)
        return [(subset, float(meta.get("weight", 1.0)), meta.get("num_samples")) for subset, meta in ratios.items()]

    subsets = _as_list(source.get("subsets") or source.get("subset") or MOCA_TRAIN_SUBSETS)
    weights = source.get("weights") or source.get("subset_weights")
    if weights is None:
        weights = [float(source.get("weight", 1.0))] * len(subsets)
    else:
        weights = [float(weight) for weight in weights]
        if len(weights) != len(subsets):
            raise ValueError("source weights must match the number of subsets")
    return [(subset, weight, None) for subset, weight in zip(subsets, weights)]


def _load_source_datasets(
    source: dict[str, Any],
    load_dataset_fn: Callable[..., Sequence[dict[str, Any]]],
) -> tuple[list[Dataset], list[float], list[Dataset]]:
    source_format = source.get("format", "colpali")
    dataset_name = source.get("name")
    if not dataset_name:
        raise ValueError(f"dataset source is missing required key 'name': {source}")
    train_datasets: list[Dataset] = []
    eval_datasets: list[Dataset] = []
    weights: list[float] = []

    if source_format == "mmeb":
        split = source.get("split") or source.get("train_split")
        if not split:
            raise ValueError(f"mmeb-format dataset source {dataset_name!r} is missing required key 'split'")
        eval_size = int(source.get("eval_size", 0) or 0)
        for subset, weight, num_samples in _source_subset_specs(source):
            data = load_dataset_fn(dataset_name, subset, split=split)
            data = _limited(data, num_samples)
            data = _limited(data, source.get("limit_train_samples"))
            data = _drop_untrainable_pairs(data, subset)
            train_data, eval_data = _split_tail_eval(data, eval_size)
            train_datasets.append(
                MultimodalRetrievalDataset(
                    train_data,
                    source_format=source_format,
                    dataset_name=dataset_name,
                    subset=subset,
                    image_root=source.get("image_root"),
                )
            )
            weights.append(weight)
            if eval_data is not None:
                eval_datasets.append(
                    MultimodalRetrievalDataset(
                        eval_data,
                        source_format=source_format,
                        dataset_name=dataset_name,
                        subset=subset,
                        image_root=source.get("image_root"),
                    )
                )
    elif source_format == "colpali":
        # Plain query/image-pair dataset, e.g. vidore/colpali_train_set: a single train/test
        # split with "query"/"image" columns, no per-subset structure or weighting.
        train_split = source.get("train_split", "train")
        data = load_dataset_fn(dataset_name, split=train_split)
        train_data = _limited(data, source.get("limit_train_samples"))
        eval_data = None
        if source.get("run_eval", True):
            eval_split = source.get("eval_split", "test")
            eval_data = load_dataset_fn(dataset_name, split=eval_split)
            eval_data = _limited(eval_data, source.get("limit_eval_samples"))

        train_datasets.append(
            MultimodalRetrievalDataset(
                train_data,
                source_format=source_format,
                dataset_name=dataset_name,
                subset=source.get("subset"),
                image_root=source.get("image_root"),
            )
        )
        weights.append(float(source.get("weight", 1.0)))
        if eval_data is not None:
            eval_datasets.append(
                MultimodalRetrievalDataset(
                    eval_data,
                    source_format=source_format,
                    dataset_name=dataset_name,
                    subset=source.get("subset"),
                    image_root=source.get("image_root"),
                )
            )
    else:
        raise ValueError(f"unknown dataset source format {source_format!r} for source {dataset_name!r}")

    return train_datasets, weights, eval_datasets


def load_multimodal_retrieval_datasets(
    dataset_config: dict[str, Any],
    load_dataset_fn: Callable[..., Sequence[dict[str, Any]]] = load_dataset,
) -> tuple[Dataset | list[Dataset], Dataset | None, bool, list[float] | None]:
    """
    Returns (train_dataset, eval_dataset, uses_multimodal, train_dataset_weights).

    When more than one source dataset is loaded, `train_dataset` is returned as a *list* of
    per-source datasets (rather than merged into one) and `train_dataset_weights` carries the
    matching per-dataset weight -- ContrastiveTrainer detects a list and samples whole,
    single-source batches via SingleDatasetBatchSampler instead of mixing sources within a
    batch, since in-batch negatives drawn across unrelated domains are typically too easy to
    be useful. With a single source, `train_dataset_weights` is None.
    """
    sources = dataset_config.get("sources")
    if sources is None:
        sources = [dataset_config]
    if not isinstance(sources, Iterable):
        raise ValueError("dataset.sources must be a list of source mappings")

    train_datasets: list[Dataset] = []
    train_weights: list[float] = []
    eval_datasets: list[Dataset] = []
    uses_multimodal = False

    for source in sources:
        source = dict(source)
        for inherited_key in ("run_eval", "limit_train_samples", "limit_eval_samples", "eval_size"):
            if inherited_key not in source and inherited_key in dataset_config:
                source[inherited_key] = dataset_config[inherited_key]
        source_format = source.get("format", dataset_config.get("format", "colpali"))
        source.setdefault("format", source_format)
        loaded_train, loaded_weights, loaded_eval = _load_source_datasets(source, load_dataset_fn)
        train_datasets.extend(loaded_train)
        train_weights.extend(loaded_weights)
        eval_datasets.extend(loaded_eval)
        uses_multimodal = uses_multimodal or source_format == "mmeb"

    if not train_datasets:
        raise ValueError("no training datasets were loaded")

    train_dataset: Dataset | list[Dataset]
    train_dataset_weights: list[float] | None
    if len(train_datasets) == 1:
        train_dataset = train_datasets[0]
        train_dataset_weights = None
    else:
        train_dataset = train_datasets
        train_dataset_weights = train_weights

    eval_dataset = None if not eval_datasets else (eval_datasets[0] if len(eval_datasets) == 1 else ConcatDataset(eval_datasets))
    return train_dataset, eval_dataset, uses_multimodal, train_dataset_weights
