from typing import Iterator, List, Optional, Sequence

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import BatchSampler, Dataset


class SingleDatasetBatchSampler(BatchSampler):
    """
    A batch sampler that draws every batch from a single source dataset, so that in-batch
    negatives are always same-domain (mixing unrelated domains inside a batch makes the
    negatives trivially easy and wastes the contrastive signal).

    Datasets are drawn with probability proportional to `weights` (uniform if not given),
    independent of their remaining size, until each dataset runs out of full batches. Sampling
    is without replacement, so given enough draws every dataset eventually yields its full
    quota of batches regardless of weight -- `weights` only shapes *when* each dataset's
    batches appear in the sequence (higher weight -> earlier). This is what matters for a
    training run that stops (via `max_steps`) well short of exhausting every source, which is
    the normal case when mixing datasets of very different sizes with skewed weights.

    Distributed training
    --------------------
    The contrastive loss gathers positives across ranks (`concat_all_gather`), so the negative
    pool at each step is the union of *all* ranks' batches. Keeping each rank's batch
    single-source is therefore not enough: every rank must be on the *same* source at the same
    step, or the gathered pool is cross-domain again.

    `accelerator.prepare(dataloader)` wraps any `batch_sampler` in Accelerate's
    `BatchSamplerShard`, which (with `split_batches=False`) hands out *consecutive* batches
    round-robin -- rank 0 gets batch 0, rank 1 gets batch 1, and so on. So this sampler emits
    batches in groups of `num_replicas`: one source is chosen per group, and the group's
    batches are consecutive, non-overlapping slices of that source. The round-robin then deals
    exactly one batch of each group to each rank, putting every rank on the same source while
    keeping their samples disjoint.

    Every rank must construct this sampler with the same `generator` seed and the same
    `num_replicas`, so all ranks generate the identical batch sequence for the round-robin to
    line up. Do not shard indices per rank here -- `BatchSamplerShard` already does that.

    Args:
        datasets (List[Dataset]): List of datasets to sample from
        batch_size (int): Per-rank batch size
        drop_last (bool): Whether to drop the last incomplete batch of each dataset
        generator (Optional[torch.Generator]): Random number generator
        weights (Optional[Sequence[float]]): Relative sampling weight per dataset
        num_replicas (Optional[int]): Number of ranks sharing this sampler, i.e. how many
            consecutive batches are emitted per source. Defaults to the active process group's
            world size, or 1 when not running distributed.
    """

    def __init__(
        self,
        datasets: List[Dataset],
        batch_size: int,
        drop_last: bool = True,
        generator: Optional[torch.Generator] = None,
        weights: Optional[Sequence[float]] = None,
        num_replicas: Optional[int] = None,
    ):
        self.datasets = datasets
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.generator = generator or torch.Generator()
        self.initial_seed = self.generator.initial_seed()

        if weights is None:
            weights = [1.0] * len(datasets)
        if len(weights) != len(datasets):
            raise ValueError("weights must have the same length as datasets")
        self.weights = [float(weight) for weight in weights]
        if any(weight <= 0 for weight in self.weights):
            raise ValueError("all dataset weights must be positive")

        if num_replicas is None:
            num_replicas = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        if num_replicas < 1:
            raise ValueError(f"num_replicas must be >= 1, got {num_replicas}")
        self.num_replicas = num_replicas
        self.group_size = self.batch_size * self.num_replicas

        # Calculate dataset sizes and create index mappings
        self.dataset_sizes = [len(dataset) for dataset in datasets]
        #### get start of each dataset #####
        self.cumsum_sizes = np.cumsum([0] + self.dataset_sizes).tolist()
        self.total_size = sum(self.dataset_sizes)

        # Create shuffled indices for each dataset
        self.indices_per_dataset = [
            torch.randperm(size, generator=self.generator).tolist() for size in self.dataset_sizes
        ]
        self.current_positions = [0] * len(datasets)

        self.available_datasets = list(range(len(datasets)))
        # Truncate to whole groups: a partial group would leave some ranks on another source.
        self.max_positions = [(size // self.group_size) * self.group_size for size in self.dataset_sizes]

    def __iter__(self) -> Iterator[List[int]]:
        # Reset state
        self.current_positions = [0] * len(self.datasets)
        self.available_datasets = list(range(len(self.datasets)))

        while self.available_datasets:
            # Build probabilities for available datasets only, driven by configured weight
            # (not remaining length -- weight expresses the desired long-run mixing ratio).
            weights = [self.weights[i] for i in self.available_datasets]
            total_weight = sum(weights)
            if total_weight <= 0:
                break  # nothing left to sample

            probs = torch.tensor(weights, dtype=torch.float) / total_weight

            dataset_idx_in_available = torch.multinomial(probs, num_samples=1, generator=self.generator).item()
            dataset_idx = self.available_datasets[dataset_idx_in_available]

            dataset_indices = self.indices_per_dataset[dataset_idx]
            group_start = self.current_positions[dataset_idx]
            group_end = group_start + self.group_size

            if group_end > self.max_positions[dataset_idx]:
                self.available_datasets.remove(dataset_idx)
                continue

            offset = self.cumsum_sizes[dataset_idx]
            for replica in range(self.num_replicas):
                batch_start = group_start + replica * self.batch_size
                batch_end = batch_start + self.batch_size
                yield [idx + offset for idx in dataset_indices[batch_start:batch_end]]

            self.current_positions[dataset_idx] = group_end

            # Remove if exhausted
            if group_end >= self.max_positions[dataset_idx]:
                self.available_datasets.remove(dataset_idx)

    def set_epoch(self, epoch):
        """
        Resets the sampler to the start of the given epoch.

        Reshuffles from `initial_seed + epoch` and consumes the same generator the source draws
        use, so set_epoch(n) reproduces epoch n exactly -- set_epoch(0) included, which restores
        the state the constructor left behind.

        Args:
            epoch (int): Epoch number
        """
        self.generator.manual_seed(self.initial_seed + epoch)
        self.indices_per_dataset = [
            torch.randperm(size, generator=self.generator).tolist() for size in self.dataset_sizes
        ]

    def __len__(self) -> int:
        return sum(size // self.group_size for size in self.dataset_sizes) * self.num_replicas
