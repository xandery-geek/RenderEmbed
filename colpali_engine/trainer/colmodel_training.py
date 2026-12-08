import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    PreTrainedModel,
    TrainerCallback,
    TrainingArguments,
)
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

from colpali_engine.collators import MultimodalRetrieverCollator, VisualRetrieverCollator
from colpali_engine.data.dataset import ColPaliEngineDataset
from colpali_engine.loss.late_interaction_losses import (
    ColbertLoss,
)
from colpali_engine.rendering import AlternativePolicySampler, VisualSubstrateRenderer
from colpali_engine.trainer.contrastive_trainer import ContrastiveTrainer
from colpali_engine.utils.gpu_stats import print_gpu_utilization, print_summary
from colpali_engine.utils.processing_utils import BaseVisualRetrieverProcessor


class MilestoneCheckpointCallback(TrainerCallback):
    def __init__(self, milestone_steps: int) -> None:
        if milestone_steps <= 0:
            raise ValueError("milestone_steps must be positive")
        self.milestone_steps = milestone_steps

    def on_save(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return control

        checkpoints = []
        for path in Path(args.output_dir).glob(f"{PREFIX_CHECKPOINT_DIR}-*"):
            if not path.is_dir():
                continue
            try:
                step = int(path.name.removeprefix(f"{PREFIX_CHECKPOINT_DIR}-"))
            except ValueError:
                continue
            checkpoints.append((step, path))

        if not checkpoints:
            return control

        latest_step = max(step for step, _ in checkpoints)
        for step, path in checkpoints:
            if step != latest_step and step % self.milestone_steps != 0:
                shutil.rmtree(path)
        return control


@dataclass
class ColModelTrainingConfig:
    model: Union[PreTrainedModel, PeftModel]
    processor: BaseVisualRetrieverProcessor
    train_dataset: Union[ColPaliEngineDataset, List[ColPaliEngineDataset]]
    train_dataset_weights: Optional[List[float]] = None
    eval_dataset: Optional[Union[ColPaliEngineDataset, Dict[str, ColPaliEngineDataset]]] = None
    tr_args: Optional[TrainingArguments] = None
    output_dir: Optional[str] = None
    max_length: int = 256
    run_eval: bool = True
    run_train: bool = True
    peft_config: Optional[LoraConfig] = None
    loss_func: Optional[Callable] = ColbertLoss()
    pretrained_peft_model_name_or_path: Optional[str] = None
    param_group_lrs: Optional[Dict[str, float]] = None
    use_multimodal_collator: bool = False
    doc_max_length: int = 2048
    num_negative: Optional[int] = None
    use_is_query: bool = False
    renderer: VisualSubstrateRenderer | None = None
    milestone_save_steps: Optional[int] = None
    semantic_negative_enabled: bool = False
    alternative_policy_sampler: AlternativePolicySampler | None = None
    """
    Config class used for training a ColVision model.
    """

    def __post_init__(self):
        """
        Initialize the model and tokenizer if not provided
        """
        if self.output_dir is None:
            sanitized_name = str(self.model.name_or_path).replace("/", "_")
            self.output_dir = f"./models/{sanitized_name}"

        if self.tr_args is None:
            print("No training arguments provided. Using default.")
            self.tr_args = TrainingArguments(output_dir=self.output_dir)
        elif self.tr_args.output_dir is None or self.tr_args.output_dir == "trainer_output":
            self.tr_args.output_dir = self.output_dir

        if isinstance(self.tr_args.learning_rate, str):
            print("Casting learning rate to float")
            self.tr_args.learning_rate = float(self.tr_args.learning_rate)

        self.tr_args.remove_unused_columns = False

        if self.pretrained_peft_model_name_or_path is not None:
            print("Loading pretrained PEFT model")
            self.model.load_adapter(self.pretrained_peft_model_name_or_path, is_trainable=True)

        if self.peft_config is not None:
            print("Configurating PEFT model")
            if self.pretrained_peft_model_name_or_path is None:
                self.model = get_peft_model(self.model, self.peft_config)
                self.model.print_trainable_parameters()
            else:
                print(f"Adapter already loaded from {self.pretrained_peft_model_name_or_path}. Not overwriting.")

    print_gpu_utilization()


class ColModelTraining:
    """
    Class that contains the training and evaluation logic for a ColVision model.
    """

    def __init__(self, config: ColModelTrainingConfig) -> None:
        self.config = config
        self.model = self.config.model
        self.current_git_hash = os.popen("git rev-parse HEAD").read().strip()
        self.train_dataset = self.config.train_dataset
        self.eval_dataset = self.config.eval_dataset
        if self.config.use_multimodal_collator:
            self.collator = MultimodalRetrieverCollator(
                processor=self.config.processor,
                max_length=self.config.max_length,
                doc_max_length=self.config.doc_max_length,
                num_negative=self.config.num_negative,
                renderer=self.config.renderer,
                semantic_negative_enabled=self.config.semantic_negative_enabled,
                alternative_policy_sampler=self.config.alternative_policy_sampler,
            )
        else:
            self.collator = VisualRetrieverCollator(
                processor=self.config.processor,
                max_length=self.config.max_length,
            )

    def train(self) -> None:
        callbacks = []
        if self.config.milestone_save_steps is not None:
            callbacks.append(
                MilestoneCheckpointCallback(self.config.milestone_save_steps)
            )
        trainer = ContrastiveTrainer(
            model=self.model,
            train_dataset=self.train_dataset,
            train_dataset_weights=self.config.train_dataset_weights,
            eval_dataset=self.eval_dataset,
            args=self.config.tr_args,
            data_collator=self.collator,
            callbacks=callbacks,
            loss_func=self.config.loss_func,
            is_vision_model=self.config.processor is not None,
            param_group_lrs=self.config.param_group_lrs,
            use_is_query=self.config.use_is_query,
        )

        trainer.args.remove_unused_columns = False

        result = trainer.train(resume_from_checkpoint=self.config.tr_args.resume_from_checkpoint)
        print_summary(result)

    def eval(self) -> None:
        raise NotImplementedError("Evaluation is not implemented yet.")

    def save(self):
        """
        Save the model with its training config, as well as the tokenizer and processor if provided.
        """
        self.model.save_pretrained(self.config.output_dir)
        self.config.processor.save_pretrained(self.config.output_dir)

        # Save git hash of the commit at beginning of training
        with open(f"{self.config.output_dir}/git_hash.txt", "w") as f:
            f.write(self.current_git_hash)
