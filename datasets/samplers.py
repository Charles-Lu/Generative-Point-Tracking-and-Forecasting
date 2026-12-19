import random

from torch.utils.data import Sampler


class BalancedValidationSampler(Sampler[int]):
    """Order all samples so that the per-step costs are balanced across ranks.

    `costs` holds one integer cost per dataset index. Each step takes
    `num_replicas * batch_size` consecutive indices of the returned order.
    """

    def __init__(self, costs, num_replicas, batch_size=1, seed=0):
        if num_replicas <= 0:
            raise ValueError("num_replicas must be positive.")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        self.costs = [int(cost) for cost in costs]
        self.num_replicas = int(num_replicas)
        self.batch_size = int(batch_size)
        self.group_size = self.num_replicas * self.batch_size
        self.seed = int(seed)
        self.epoch = 0

    def _build_groups(self, selected_indices, rng):
        sorted_indices = sorted(selected_indices, key=lambda idx: (-self.costs[idx], idx))
        groups = []

        for start in range(0, len(sorted_indices), self.group_size):
            chunk = sorted_indices[start:start + self.group_size]
            bucket_indices = [[] for _ in range(self.num_replicas)]
            bucket_costs = [0] * self.num_replicas

            for idx in chunk:
                available_ranks = [
                    rank for rank, bucket in enumerate(bucket_indices)
                    if len(bucket) < self.batch_size
                ]
                best_rank = min(
                    available_ranks,
                    key=lambda rank: (bucket_costs[rank], len(bucket_indices[rank]), rank),
                )
                bucket_indices[best_rank].append(idx)
                bucket_costs[best_rank] += self.costs[idx]

            bucket_order = list(range(self.num_replicas))
            rng.shuffle(bucket_order)
            groups.append([idx for bucket_id in bucket_order for idx in bucket_indices[bucket_id]])

        return groups

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        if not self.costs:
            return iter([])

        rng = random.Random(self.seed + self.epoch)
        groups = self._build_groups(list(range(len(self.costs))), rng)
        complete_groups = [group for group in groups if len(group) == self.group_size]
        tail_groups = [group for group in groups if len(group) != self.group_size]
        rng.shuffle(complete_groups)

        flat_indices = []
        for group in complete_groups + tail_groups:
            flat_indices.extend(group)
        return iter(flat_indices)

    def __len__(self):
        return len(self.costs)
