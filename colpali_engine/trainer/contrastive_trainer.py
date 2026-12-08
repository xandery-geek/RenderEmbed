import inspect
from functools import partial
from typing import Optional

import datasets
import torch
from torch.distributed.nn.functional import all_gather  # PyTorch ≥ 2.1
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from transformers import Trainer, is_datasets_available
from transformers.trainer_optimizer import is_optimizer_factory
from transformers.trainer_utils import seed_worker

from colpali_engine.data.sampler import SingleDatasetBatchSampler


def concat_all_gather(t: torch.Tensor) -> torch.Tensor:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.cat(all_gather(t), dim=0)  # keeps grad graph
    return t


def concat_all_gather_no_grad(t: torch.Tensor) -> torch.Tensor:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        gathered = [torch.empty_like(t) for _ in range(torch.distributed.get_world_size())]
        torch.distributed.all_gather(gathered, t)
        return torch.cat(gathered, dim=0)
    return t


class ContrastiveTrainer(Trainer):
    def __init__(
        self,
        loss_func,
        is_vision_model,
        compute_symetric_loss=False,
        param_group_lrs: Optional[dict[str, float]] = None,
        use_is_query: bool = False,
        train_dataset_weights: Optional[list[float]] = None,
        *args,
        **kwargs,
    ):
        # The batch sampler indexes into the concatenation using per-dataset offsets, and
        # truncates each source to whole batch groups itself, so no rounding is needed here.
        if isinstance(kwargs["train_dataset"], list):
            train_dataset_list = kwargs["train_dataset"]
            kwargs["train_dataset"] = ConcatDataset(train_dataset_list)
        else:
            train_dataset_list = None
            train_dataset_weights = None

        if isinstance(kwargs["eval_dataset"], list):
            eval_dataset_list = kwargs["eval_dataset"]
            kwargs["eval_dataset"] = ConcatDataset(eval_dataset_list)
        else:
            eval_dataset_list = None

        super().__init__(*args, **kwargs)
        self.loss_func = loss_func
        self.is_vision_model = is_vision_model  # Unused argument, will be removed in 0.4.0
        self.args.remove_unused_columns = False  # Safety, don't remove dataset columns from dataloader
        self.train_dataset_list = train_dataset_list
        self.train_dataset_weights = train_dataset_weights
        self.eval_dataset_list = eval_dataset_list
        self.compute_symetric_loss = compute_symetric_loss
        self.param_group_lrs = dict(param_group_lrs) if param_group_lrs else {}
        self.use_is_query = bool(use_is_query)
        loss_parameters = inspect.signature(loss_func.forward).parameters
        self._loss_accepts_target_ids = "target_ids" in loss_parameters
        self._loss_accepts_alt_docs = "alt_doc_embeddings" in loss_parameters
        self._loss_component_sums: dict[str, torch.Tensor] = {}
        self._loss_component_count = 0
        self._set_collator_prefixes(self.data_collator)

    def _param_group_lr(self, name: str) -> float:
        """
        Resolve the learning rate of a parameter from its name.

        The first `param_group_lrs` key contained in the parameter name wins; parameters
        matching no key keep `args.learning_rate`.
        """
        for pattern, lr in self.param_group_lrs.items():
            if pattern in name:
                return float(lr)
        return self.args.learning_rate

    def _build_param_group_optimizer(self, opt_model) -> torch.optim.Optimizer:
        """
        Build an optimizer whose parameter groups carry per-module learning rates.

        Mirrors `Trainer.create_optimizer`'s decay/no-decay split and adds a learning
        rate axis on top of it, so every group is (learning rate, weight decay).
        """
        decay_parameters = self.get_decay_parameter_names(opt_model)

        buckets: dict[tuple[float, bool], list[torch.nn.Parameter]] = {}
        for name, param in opt_model.named_parameters():
            if not param.requires_grad:
                continue
            buckets.setdefault((self._param_group_lr(name), name in decay_parameters), []).append(param)

        grouped_parameters = [
            {
                "params": params,
                "lr": lr,
                "weight_decay": self.args.weight_decay if applies_decay else 0.0,
            }
            for (lr, applies_decay), params in buckets.items()
        ]

        if self.optimizer_cls_and_kwargs is not None:
            optimizer_cls, optimizer_kwargs = self.optimizer_cls_and_kwargs
        else:
            optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args, opt_model)

        # These optimizers build their own parameter groups, so per-group learning rates
        # would be silently dropped.
        if is_optimizer_factory(optimizer_cls) or {"params", "model", "optimizer_dict"} & set(optimizer_kwargs):
            raise ValueError(
                f"param_group_lrs is not supported with optimizer {optimizer_cls}, which manages its own "
                "parameter groups. Remove training.param_group_lrs or pick another optimizer."
            )

        return optimizer_cls(grouped_parameters, **optimizer_kwargs)

    def create_optimizer(self, model=None) -> torch.optim.Optimizer:
        if self.optimizer is None and self.param_group_lrs:
            self.optimizer = self._build_param_group_optimizer(self.model if model is None else model)
        return super().create_optimizer(model)

    def _set_collator_prefixes(self, data_collator) -> None:
        self.query_prefix = data_collator.query_prefix
        self.pos_prefix = data_collator.pos_doc_prefix
        self.neg_prefix = data_collator.neg_doc_prefix
        self.alt_prefix = getattr(data_collator, "alt_doc_prefix", "alt_doc_")
        self.image_indexed_keys = set(data_collator.image_indexed_keys)

    def get_train_dataloader(self) -> DataLoader:
        """
        Returns the training [`~torch.utils.data.DataLoader`].

        Will use no sampler if `train_dataset` does not implement `__len__`, a random sampler (adapted to distributed
        training if necessary) otherwise.

        Subclass and override this method if you want to inject some custom behavior.
        """
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        if self.train_dataset_list is None:
            # If no dataset list, use the default behavior
            return super().get_train_dataloader()

        dataset = self.train_dataset
        description = "Training"
        sampler_fn = self._get_train_sampler
        is_training = True
        dataloader_key = None

        data_collator = self.data_collator
        if is_datasets_available() and isinstance(dataset, datasets.Dataset):
            dataset = self._remove_unused_columns(dataset, description=description)
        else:
            data_collator = self._get_collator_with_removed_columns(self.data_collator, description=description)

        dataloader_params = {
            ######### don't set batch size, mutually exclusive from batch sampler ######
            "collate_fn": data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
        }

        if not isinstance(dataset, torch.utils.data.IterableDataset):
            if sampler_fn is not None:
                ###### batch_sampler set instead of sampler in trainer code #######
                ###### drop_last is mutually exclusive with it, and handled inside the sampler
                dataloader_params["batch_sampler"] = sampler_fn()
            else:
                dataloader_params["drop_last"] = self.args.dataloader_drop_last
            dataloader_params["prefetch_factor"] = self.args.dataloader_prefetch_factor
            if is_training:
                dataloader_params["worker_init_fn"] = partial(
                    seed_worker, num_workers=self.args.dataloader_num_workers, rank=self.args.process_index
                )

        dataloader = DataLoader(dataset, **dataloader_params)

        # Accelerator.free_memory() will destroy the references, so
        # we need to store the non-prepared version for eval dataloaders.
        if dataloader_key is not None and self.args.dataloader_persistent_workers:
            if hasattr(self, "_eval_dataloaders"):
                self._eval_dataloaders[dataloader_key] = dataloader
            else:
                self._eval_dataloaders = {dataloader_key: dataloader}

        return self.accelerator.prepare(dataloader)

    def _get_train_sampler(self, train_dataset: Optional[Dataset] = None) -> Optional[torch.utils.data.Sampler]:
        if self.train_dataset_list is None:
            return super()._get_train_sampler(train_dataset)

        # Seed and world size must match on every rank; see SingleDatasetBatchSampler.
        generator = torch.Generator()
        generator.manual_seed(self.args.seed)
        return SingleDatasetBatchSampler(
            self.train_dataset_list,
            self.args.train_batch_size,
            drop_last=self.args.dataloader_drop_last,
            generator=generator,
            weights=self.train_dataset_weights,
            num_replicas=max(1, self.args.world_size),
        )

    def _compute_loss_from_outputs(
        self,
        query_outputs,
        pos_target_outputs,
        neg_target_outputs=None,
        target_ids=None,
        alt_target_outputs=None,
    ):
        offset = 0
        batch_size = query_outputs.size(0)
        # Gathered on every micro-step, not only on sync steps: the in-batch negative pool must
        # not shrink between gradient-accumulation micro-batches.
        if self.accelerator.num_processes > 1:
            pos_target_outputs = self.accelerator.pad_across_processes(
                pos_target_outputs, dim=1, pad_index=0, pad_first=True
            )
            pos_target_outputs = concat_all_gather(pos_target_outputs)
            rank = self.accelerator.process_index
            offset = rank * batch_size
            if target_ids is not None:
                target_ids = concat_all_gather_no_grad(target_ids)

        extra_kwargs = {"target_ids": target_ids} if self._loss_accepts_target_ids else {}
        if alt_target_outputs is not None:
            extra_kwargs["alt_doc_embeddings"] = alt_target_outputs

        if neg_target_outputs is not None:
            loss = self.loss_func(
                query_embeddings=query_outputs,
                doc_embeddings=pos_target_outputs,
                neg_doc_embeddings=neg_target_outputs,
                offset=offset,
                **extra_kwargs,
            )
        else:
            loss = self.loss_func(
                query_embeddings=query_outputs,
                doc_embeddings=pos_target_outputs,
                offset=offset,
                **extra_kwargs,
            )

        return loss

    def _get_loss_component_metrics(self) -> dict[str, torch.Tensor | float]:
        components = getattr(self.loss_func, "last_loss_components", None)
        if not components:
            return {}

        metrics = {}
        for name, value in components.items():
            if isinstance(value, torch.Tensor):
                value = value.detach()
                if value.ndim > 0:
                    value = value.mean()
            metrics[name] = value
        return metrics

    def _average_loss_component_metrics(
        self,
        first: dict[str, torch.Tensor | float],
        second: dict[str, torch.Tensor | float],
    ) -> dict[str, torch.Tensor | float]:
        if not first:
            return second
        if not second:
            return first

        averaged = {}
        for key in first.keys() & second.keys():
            averaged[key] = (first[key] + second[key]) / 2
        return averaged

    def _accumulate_loss_component_metrics(
        self, metrics: dict[str, torch.Tensor | float]
    ) -> None:
        if not metrics:
            return
        for name, value in metrics.items():
            if not isinstance(value, torch.Tensor):
                value = torch.tensor(float(value), device=self.args.device)
            value = value.detach().float()
            if name in self._loss_component_sums:
                self._loss_component_sums[name] += value
            else:
                self._loss_component_sums[name] = value
        self._loss_component_count += 1

    def log(self, logs: dict[str, float], *args, **kwargs) -> None:
        if "loss" in logs and self._loss_component_count:
            logs = dict(logs)
            names = tuple(self._loss_component_sums)
            values = torch.stack([self._loss_component_sums[name] for name in names])
            totals = torch.cat(
                [values, values.new_tensor([self._loss_component_count])]
            )
            totals = self.accelerator.reduce(totals, reduction="sum")
            count = totals[-1]
            for index, name in enumerate(names):
                logs.setdefault(name, (totals[index] / count).item())
            self._loss_component_sums = {}
            self._loss_component_count = 0
        return super().log(logs, *args, **kwargs)

    def _reshape_neg_doc_inputs(self, inputs):
        """
        Helper function to reshape negative doc inputs to (batch_size * num_neg_docs, ...)
        """
        neg_doc_inputs = {k[len(self.neg_prefix) :]: v for k, v in inputs.items() if k.startswith(self.neg_prefix)}

        for k in neg_doc_inputs:
            if k in self.image_indexed_keys:
                continue
            # go from (batch_size, num_neg_docs, ...) to (batch_size * num_neg_docs, ...)
            neg_doc_inputs[k] = neg_doc_inputs[k].view(-1, *neg_doc_inputs[k].shape[2:])

        return neg_doc_inputs

    def _reshape_neg_doc_outputs(self, neg_doc_outputs, num_neg_docs):
        """
        Helper function to reshape negative doc outputs to (batch_size, num_neg_docs, ...)
        """
        neg_doc_outputs = neg_doc_outputs.view(-1, num_neg_docs, *neg_doc_outputs.shape[1:])

        return neg_doc_outputs

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        query_inputs = {k[len(self.query_prefix) :]: v for k, v in inputs.items() if k.startswith(self.query_prefix)}
        if self.use_is_query:
            query_inputs["is_query"] = True
        query_outputs = model(**query_inputs)
        # feed only kwargs with 'doc_' prefix
        doc_inputs = {k[len(self.pos_prefix) :]: v for k, v in inputs.items() if k.startswith(self.pos_prefix)}
        if self.use_is_query:
            doc_inputs["is_query"] = False
        doc_outputs = model(**doc_inputs)

        alt_doc_outputs = None
        if f"{self.alt_prefix}input_ids" in inputs:
            if not self._loss_accepts_alt_docs:
                raise ValueError("the configured loss does not accept alt_doc_embeddings")
            alt_doc_inputs = {
                key[len(self.alt_prefix) :]: value
                for key, value in inputs.items()
                if key.startswith(self.alt_prefix)
            }
            if self.use_is_query:
                alt_doc_inputs["is_query"] = False
            alt_doc_outputs = model(**alt_doc_inputs)

        if "neg_doc_input_ids" in inputs:
            # Negative docs are not gathered across processes, so we can use them without offset
            num_negs = inputs["neg_doc_input_ids"].size(1)
            neg_doc_inputs = self._reshape_neg_doc_inputs(inputs)
            if self.use_is_query:
                neg_doc_inputs["is_query"] = False
            neg_doc_outputs = model(**neg_doc_inputs)
            neg_doc_outputs = self._reshape_neg_doc_outputs(neg_doc_outputs, num_negs)
        else:
            neg_doc_outputs = None

        target_ids = inputs.get("target_ids")

        # query -> doc loss
        loss = self._compute_loss_from_outputs(
            query_outputs,
            doc_outputs,
            neg_doc_outputs,
            target_ids,
            alt_doc_outputs,
        )
        loss_metrics = self._get_loss_component_metrics()

        if self.compute_symetric_loss:
            assert neg_doc_outputs is None, "Symmetric loss is not compatible with negative documents."
            # doc -> query loss
            sym_loss = self._compute_loss_from_outputs(doc_outputs, query_outputs)
            sym_loss_metrics = self._get_loss_component_metrics()
            loss = (loss + sym_loss) / 2
            loss_metrics = self._average_loss_component_metrics(loss_metrics, sym_loss_metrics)

        self._accumulate_loss_component_metrics(loss_metrics)

        return (loss, (query_outputs, doc_outputs)) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=True):
        """This function is used to generate predictions and return the loss for the given inputs."""
        if not prediction_loss_only:
            raise ValueError("prediction_step is only called with prediction_loss_only=True")

        with torch.no_grad():
            query_inputs = {k[len(self.query_prefix) :]: v for k, v in inputs.items() if k.startswith(self.query_prefix)}
            doc_inputs = {k[len(self.pos_prefix) :]: v for k, v in inputs.items() if k.startswith(self.pos_prefix)}
            if self.use_is_query:
                query_inputs["is_query"] = True
                doc_inputs["is_query"] = False
            query_outputs = model(**query_inputs)
            doc_outputs = model(**doc_inputs)
            if "neg_doc_input_ids" in inputs:
                neg_doc_inputs = self._reshape_neg_doc_inputs(inputs)
                if self.use_is_query:
                    neg_doc_inputs["is_query"] = False
                num_negs = inputs["neg_doc_input_ids"].size(1)
                neg_doc_outputs = model(**neg_doc_inputs)
                neg_doc_outputs = self._reshape_neg_doc_outputs(neg_doc_outputs, num_negs)
                loss = self.loss_func(query_outputs, doc_outputs, neg_doc_outputs)
                return loss, None, None

            loss = self.loss_func(query_outputs, doc_outputs)
            return loss, None, None
