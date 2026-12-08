import argparse
import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig
from peft.utils import cast_mixed_precision_params
from transformers import TrainingArguments, set_seed

from colpali_engine.data.dataset import ColPaliEngineDataset
from colpali_engine.data.multimodal_dataset import load_multimodal_retrieval_datasets
from colpali_engine.loss.late_interaction_losses import (
    ColbertInBatchNegativeLoss,
    ColbertLoss,
    ColbertNegativeCELoss,
)
from colpali_engine.models import MMQwen2_5_Processor, RenderQwen2_5
from colpali_engine.rendering.alternative import (
    build_alternative_policy_sampler,
    load_alternative_policy_configs,
)
from colpali_engine.rendering.factory import build_renderer
from colpali_engine.trainer.colmodel_torch_training import ColModelTorchTraining
from colpali_engine.trainer.colmodel_training import ColModelTraining, ColModelTrainingConfig


NEGATIVE_LOSS_TYPES = ("negative_ce", "in_batch_negative")


DEFAULT_CONFIG: dict[str, Any] = {
    "model": {
        "base_model": "vidore/colqwen2.5-base",
        "model_class": "renderqwen2_5",
        "num_query_meta_tokens": 16,
        "num_doc_meta_tokens": 64,
        "query_anchor_layout": "append",
        "doc_anchor_layout": "append",
        "anchor_tokens_per_group": 1,
        "fused_hidden_layers": None,
        "layer_fusion_init": "last_dominant",
        "layer_fusion_init_alpha": 1.0,
        "hidden_fusion_type": "scalar_mix",
        "hidden_fusion_mlp_ratio": 1.0,
        "dim": 128,
        "torch_dtype": "bfloat16",
        "attn_implementation": "flash_attention_2",
    },
    "processor": {
        "min_num_visual_tokens": None,
        "max_num_visual_tokens": 768,
        "max_length": 2048,
        "doc_max_length": 2048,
        "processor_max_length": None,
    },
    "rendering": {
        "enabled": False,
        "policy": {
            "packing_template": "single_column",
            "min_width": 400,
            "max_width": 784,
            "font_family": "sans-serif",
            "font_size": 20,
            "spacing": 8,
            "text_columns": 1,
            "missing_glyph_policy": "error",
        },
    },
    "interventional_learning": {
        "enabled": False,
        "semantic_negative_enabled": True,
        "rendering_consistency_weight": 0.1,
        "alternative_rendering": {
            "configs_file": None,
            "alternatives": None,
        },
    },
    "dataset": {
        "name": "vidore/colpali_train_set",
        "format": "colpali",
        "sources": None,
        "train_split": "train",
        "eval_split": "test",
        "pos_target_column_name": "image",
        "limit_train_samples": None,
        "limit_eval_samples": None,
        "run_eval": True,
        "eval_size": 0,
        "num_negative": None,
        "use_multimodal_collator": False,
    },
    "loss": {
        "type": "negative_ce",
        "temperature": 0.02,
        "normalize_scores": True,
        "use_smooth_max": False,
        "pos_aware_negative_filtering": False,
        "mask_duplicate_targets": False,
        "in_batch_term_weight": 0.5,
    },
    "training": {
        "output_dir": "outputs/residual_mvr_qwen2_5",
        "trainer": "hf",
        "num_train_epochs": 5,
        "per_device_train_batch_size": 64,
        "per_device_eval_batch_size": 16,
        "gradient_accumulation_steps": 1,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "bf16": True,
        "eval_strategy": "steps",
        "dataloader_num_workers": 8,
        "dataloader_pin_memory": True,
        "dataloader_prefetch_factor": None,
        "dataloader_persistent_workers": False,
        "save_steps": 500,
        "logging_steps": 10,
        "eval_steps": 100,
        "warmup_steps": 100,
        "learning_rate": 2e-4,
        "param_group_lrs": None,
        "save_total_limit": 1,
        "milestone_save_steps": None,
        "resume_from_checkpoint": None,
        "max_steps": -1,
        "report_to": "wandb",
        "wandb_project": None,
        "remove_unused_columns": False,
        "ddp_find_unused_parameters": False,
    },
    "peft": {
        "enabled": True,
        "r": 32,
        "lora_alpha": 32,
        "lora_dropout": 0.1,
        "init_lora_weights": "gaussian",
        "bias": "none",
        "task_type": "FEATURE_EXTRACTION",
        "target_modules": ".*(language_model)(?!.*visual).*(down_proj|gate_proj|up_proj|k_proj|q_proj|v_proj|o_proj).*$",
        "modules_to_save": ["custom_text_proj", "query_meta_tokens", "doc_meta_tokens", "layer_fusion"],
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description="Train Residual MVR with a YAML config")
    parser.add_argument("--config-file", type=Path, required=True, help="YAML config file")
    return parser.parse_args()


def _deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_update(merged[key], value)
        else:
            merged[key] = value
    return merged


def _require(config: dict[str, Any], dotted_key: str) -> None:
    current: Any = config
    for part in dotted_key.split("."):
        if not isinstance(current, dict) or current.get(part) in (None, ""):
            raise ValueError(f"Missing required config key: {dotted_key}")
        current = current[part]


def _prepare_interventional_learning(config: dict[str, Any]) -> None:
    interventional = config.get("interventional_learning")
    if not isinstance(interventional, dict):
        raise ValueError("interventional_learning must be a mapping")
    enabled = interventional.get("enabled")
    if not isinstance(enabled, bool):
        raise ValueError("interventional_learning.enabled must be a boolean")
    if not enabled:
        return

    semantic_negative_enabled = interventional.get("semantic_negative_enabled")
    if not isinstance(semantic_negative_enabled, bool):
        raise ValueError(
            "interventional_learning.semantic_negative_enabled must be a boolean"
        )
    rendering_consistency_weight = interventional["rendering_consistency_weight"]
    if not semantic_negative_enabled and rendering_consistency_weight <= 0:
        return

    if not config["rendering"].get("enabled"):
        raise ValueError("interventional_learning requires rendering.enabled: true")
    if config["dataset"].get("num_negative") != 1:
        raise ValueError("interventional_learning requires exactly one negative")
    if config["loss"].get("type") != "in_batch_negative":
        raise ValueError("interventional_learning requires loss.type: in_batch_negative")
    if config["training"].get("trainer") != "hf":
        raise ValueError("interventional_learning requires training.trainer: hf")
    if rendering_consistency_weight <= 0:
        return

    alternative = interventional.get("alternative_rendering")
    if not isinstance(alternative, dict):
        raise ValueError(
            "interventional_learning.alternative_rendering must be a mapping"
        )
    if alternative.get("alternatives") is not None:
        return
    configs_file = alternative.get("configs_file")
    if not isinstance(configs_file, (str, Path)) or not str(configs_file):
        raise ValueError(
            "interventional_learning.alternative_rendering.configs_file is required"
        )
    alternative["alternatives"] = load_alternative_policy_configs(configs_file)


def load_renderqwen25_config(config_file: str | Path) -> dict[str, Any]:
    with Path(config_file).open("r", encoding="utf-8") as f:
        user_config = yaml.safe_load(f) or {}
    if not isinstance(user_config, dict):
        raise ValueError("Residual MVR config must be a YAML mapping")

    config = _deep_update(DEFAULT_CONFIG, user_config)
    if not config.get("dataset", {}).get("sources"):
        _require(config, "dataset.name")
    _require(config, "training.output_dir")

    if config["loss"]["type"] not in NEGATIVE_LOSS_TYPES:
        raise ValueError(f"loss.type must be one of {NEGATIVE_LOSS_TYPES}")
    if config["training"]["trainer"] not in {"hf", "torch"}:
        raise ValueError("training.trainer must be either 'hf' or 'torch'")
    if (
        config["training"].get("milestone_save_steps") is not None
        and config["training"].get("save_total_limit") is not None
    ):
        raise ValueError(
            "training.save_total_limit must be null when milestone_save_steps is enabled"
        )
    if config["training"]["dataloader_persistent_workers"] and not config["training"]["dataloader_num_workers"]:
        raise ValueError(
            "training.dataloader_persistent_workers requires dataloader_num_workers > 0"
        )
    _prepare_interventional_learning(config)

    model_config = config["model"]
    processor_config = config["processor"]
    layout_anchor_counts = {
        "query_anchor_layout": int(model_config["num_query_meta_tokens"]),
        "doc_anchor_layout": int(model_config["num_doc_meta_tokens"]),
    }
    for field in layout_anchor_counts:
        layout = model_config[field]
        if layout not in {"append", "interleave"}:
            raise ValueError(f"model.{field} must be either 'append' or 'interleave'")

    interleaved_anchor_counts = [
        count
        for field, count in layout_anchor_counts.items()
        if model_config[field] == "interleave"
    ]
    if interleaved_anchor_counts:
        if not config["rendering"].get("enabled"):
            raise ValueError(
                "An interleaved query/doc anchor layout requires rendering.enabled: true: the interleave "
                "layout splits a visual token span, which only a rendered substrate guarantees"
            )
        anchors_per_group = int(model_config["anchor_tokens_per_group"])
        if anchors_per_group <= 0:
            raise ValueError("model.anchor_tokens_per_group must be strictly positive")
        if any(count % anchors_per_group for count in interleaved_anchor_counts):
            raise ValueError(
                "Anchor counts for interleaved roles must be divisible by "
                "model.anchor_tokens_per_group"
            )
        required_visual_tokens = max(
            count // anchors_per_group for count in interleaved_anchor_counts
        )
        min_visual_tokens = processor_config.get("min_num_visual_tokens")
        if min_visual_tokens is None or int(min_visual_tokens) < required_visual_tokens:
            raise ValueError(
                "processor.min_num_visual_tokens must be at least "
                f"{required_visual_tokens} for the configured interleave anchor groups"
            )
    return config


def save_training_config(config: dict[str, Any], output_dir: str | Path) -> None:
    destination = Path(output_dir) / "training_config.yaml"
    with destination.open("w", encoding="utf-8") as output:
        yaml.safe_dump(config, output, sort_keys=False)


def _torch_dtype(name: str):
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float16":
        return torch.float16
    if name == "float32":
        return torch.float32
    raise ValueError(f"Unsupported model.torch_dtype: {name}")


def _build_processor_kwargs(processor_config: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in processor_config.items()
        if value is not None and key not in {"max_length", "doc_max_length"}
    }


def _build_model_kwargs(model_config: dict[str, Any]) -> dict[str, Any]:
    model_kwargs = {key: value for key, value in model_config.items() if key not in {"base_model", "model_class"}}
    if "torch_dtype" in model_kwargs:
        model_kwargs["torch_dtype"] = _torch_dtype(model_kwargs["torch_dtype"])
    return {key: value for key, value in model_kwargs.items() if value is not None}


def _load_dataset_subset(dataset_name: str, split: str, limit_samples: int | None):
    dataset = load_dataset(dataset_name, split=split)
    if limit_samples is not None:
        dataset = dataset.select(range(limit_samples))
    return dataset


def build_training_config(config: dict[str, Any]) -> ColModelTrainingConfig:
    rendering_config = config["rendering"]
    interventional_config = config["interventional_learning"]
    model_config = config["model"]
    processor_config = config["processor"]
    dataset_config = config["dataset"]
    loss_config = config["loss"]
    training_config = config["training"]
    peft_config = config["peft"]

    num_negative = int(dataset_config["num_negative"] or 0)
    interventional_enabled = interventional_config["enabled"]
    semantic_negative_enabled = (
        interventional_enabled
        and interventional_config["semantic_negative_enabled"]
    )
    rendering_consistency_weight = (
        interventional_config["rendering_consistency_weight"]
        if interventional_enabled
        else 0.0
    )
    loss_kwargs = dict(
        temperature=loss_config["temperature"],
        normalize_scores=loss_config["normalize_scores"],
        use_smooth_max=loss_config["use_smooth_max"],
        pos_aware_negative_filtering=loss_config["pos_aware_negative_filtering"],
        mask_duplicate_targets=loss_config["mask_duplicate_targets"],
        # Meta-token queries carry no padding, so length must not be inferred from a zero mask.
        query_length_strategy="all_tokens",
    )
    if num_negative == 0:
        loss_func = ColbertLoss(**loss_kwargs)
    elif loss_config["type"] == "in_batch_negative":
        loss_func = ColbertInBatchNegativeLoss(
            rendering_consistency_weight=rendering_consistency_weight,
            **loss_kwargs,
        )
    else:
        loss_func = ColbertNegativeCELoss(
            in_batch_term_weight=loss_config["in_batch_term_weight"], **loss_kwargs
        )

    if training_config["wandb_project"]:
        os.environ["WANDB_PROJECT"] = training_config["wandb_project"]

    run_eval = bool(dataset_config["run_eval"])
    eval_strategy = "no" if not run_eval else training_config["eval_strategy"]

    renderer = build_renderer(rendering_config)
    alternative_policy_sampler = None
    if rendering_consistency_weight > 0:
        alternative_policy_sampler = build_alternative_policy_sampler(
            interventional_config["alternative_rendering"]["alternatives"]
        )
    processor = MMQwen2_5_Processor.from_pretrained(
        pretrained_model_name_or_path=model_config["base_model"],
        **_build_processor_kwargs(processor_config),
    )
    model = RenderQwen2_5.from_pretrained(
        pretrained_model_name_or_path=model_config["base_model"],
        **_build_model_kwargs(model_config),
    )

    use_multimodal_collator = bool(
        dataset_config.get("use_multimodal_collator")
        or dataset_config.get("sources")
        or dataset_config.get("format") == "mmeb"
    )
    train_dataset_weights = None
    if use_multimodal_collator:
        train_dataset, eval_dataset, _, train_dataset_weights = load_multimodal_retrieval_datasets(dataset_config)
        if not run_eval:
            eval_dataset = None
    else:
        train_dataset = ColPaliEngineDataset(
            _load_dataset_subset(
                dataset_config["name"],
                dataset_config["train_split"],
                dataset_config["limit_train_samples"],
            ),
            pos_target_column_name=dataset_config["pos_target_column_name"],
        )
        eval_dataset = None
        if run_eval:
            eval_dataset = ColPaliEngineDataset(
                _load_dataset_subset(
                    dataset_config["name"],
                    dataset_config["eval_split"],
                    dataset_config["limit_eval_samples"],
                ),
                pos_target_column_name=dataset_config["pos_target_column_name"],
            )

    col_config = ColModelTrainingConfig(
        output_dir=training_config["output_dir"],
        processor=processor,
        model=model,
        train_dataset=train_dataset,
        train_dataset_weights=train_dataset_weights,
        eval_dataset=eval_dataset,
        max_length=processor_config["max_length"],
        doc_max_length=processor_config["doc_max_length"],
        run_eval=run_eval,
        loss_func=loss_func,
        param_group_lrs=training_config["param_group_lrs"],
        milestone_save_steps=training_config["milestone_save_steps"],
        use_multimodal_collator=use_multimodal_collator,
        num_negative=dataset_config["num_negative"],
        use_is_query=use_multimodal_collator,
        renderer=renderer,
        semantic_negative_enabled=semantic_negative_enabled,
        alternative_policy_sampler=alternative_policy_sampler,
        tr_args=TrainingArguments(
            output_dir=None,
            num_train_epochs=training_config["num_train_epochs"],
            per_device_train_batch_size=training_config["per_device_train_batch_size"],
            gradient_accumulation_steps=training_config["gradient_accumulation_steps"],
            gradient_checkpointing=training_config["gradient_checkpointing"],
            gradient_checkpointing_kwargs=training_config["gradient_checkpointing_kwargs"],
            bf16=training_config["bf16"],
            per_device_eval_batch_size=training_config["per_device_eval_batch_size"],
            eval_strategy=eval_strategy,
            dataloader_num_workers=training_config["dataloader_num_workers"],
            dataloader_pin_memory=training_config["dataloader_pin_memory"],
            dataloader_prefetch_factor=training_config["dataloader_prefetch_factor"],
            dataloader_persistent_workers=training_config.get(
                "dataloader_persistent_workers", False
            ),
            save_steps=training_config["save_steps"],
            logging_steps=training_config["logging_steps"],
            eval_steps=training_config["eval_steps"],
            warmup_steps=training_config["warmup_steps"],
            learning_rate=training_config["learning_rate"],
            save_total_limit=training_config["save_total_limit"],
            resume_from_checkpoint=training_config["resume_from_checkpoint"],
            max_steps=training_config["max_steps"],
            report_to=training_config["report_to"],
            run_name=Path(training_config["output_dir"]).name,
            remove_unused_columns=training_config["remove_unused_columns"],
            ddp_find_unused_parameters=training_config["ddp_find_unused_parameters"],
        ),
        peft_config=LoraConfig(
            r=peft_config["r"],
            lora_alpha=peft_config["lora_alpha"],
            lora_dropout=peft_config["lora_dropout"],
            init_lora_weights=peft_config["init_lora_weights"],
            bias=peft_config["bias"],
            task_type=peft_config["task_type"],
            target_modules=peft_config["target_modules"],
            modules_to_save=peft_config["modules_to_save"],
        )
        if peft_config["enabled"]
        else None,
    )
    return col_config


def run_training(config_file: str | Path) -> None:
    set_seed(42)
    loaded_config = load_renderqwen25_config(config_file)
    config = build_training_config(loaded_config)

    if loaded_config["peft"]["enabled"] and loaded_config["training"]["bf16"]:
        # Keep trainable params (LoRA + modules_to_save) in fp32 as master weights and
        # leave the frozen backbone in the loaded dtype; autocast handles the compute.
        cast_mixed_precision_params(config.model, dtype=_torch_dtype(loaded_config["model"]["torch_dtype"]))

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_training_config(loaded_config, output_dir)

    trainer = (
        ColModelTraining(config)
        if loaded_config["training"]["trainer"] == "hf"
        else ColModelTorchTraining(config)
    )
    trainer.train()
    trainer.save()


if __name__ == "__main__":
    args = parse_args()
    run_training(args.config_file)
