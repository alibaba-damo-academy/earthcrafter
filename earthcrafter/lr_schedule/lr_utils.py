import torch
import numpy as np
import math
from torch.optim.lr_scheduler import _LRScheduler


class WarmupIterLRScheduler(_LRScheduler):
    def __init__(
            self,
            optimizer,
            warmup_iters=3000,
            scheduler_type='cosine',
            total_iters=None,
            warmup_lr_init=1e-6,
            warmup_prefix=True,
            power=2.0,  # power for polynomial decay
            min_lr=1e-6,  # minimum learning rate
            **kwargs
    ):
        """
        Parameters:
        - optimizer: torch optimizer
        - warmup_iters: number of warmup iterations
        - scheduler_type: type of scheduling after warmup
                        ['cosine', 'linear', 'step', 'constant', 'poly']
        - total_iters: total training iterations
        - warmup_lr_init: initial learning rate for warmup
        - warmup_prefix: if True, warmup_iters not counted in total_iters
        - power: power for polynomial decay
        - min_lr: minimum learning rate
        """
        self.warmup_iters = warmup_iters
        self.scheduler_type = scheduler_type
        self.warmup_lr_init = warmup_lr_init
        self.warmup_prefix = warmup_prefix
        self.total_iters = total_iters
        self.power = power
        self.min_lr = min_lr

        # Get initial lr for each param group
        self.base_lrs = []
        for group in optimizer.param_groups:
            self.base_lrs.append(group['lr'])

        super().__init__(optimizer, last_epoch=-1)

        print('[WarmupIterLRScheduler]scheduler_type:{}  warmup_iters:{}, {}  min_lr:{}'.format(scheduler_type, warmup_iters, warmup_lr_init, min_lr))

    def get_lr(self):
        """Calculate learning rate according to iteration number"""
        iter_num = self.last_epoch + 1  # current iteration

        # Warmup phase
        if iter_num < self.warmup_iters:
            return self._get_warmup_lr(iter_num)

        # After warmup phase
        if self.warmup_prefix:
            iter_num = iter_num - self.warmup_iters

        if self.scheduler_type == 'cosine':
            return self._get_cosine_lr(iter_num)
        elif self.scheduler_type == 'linear':
            return self._get_linear_lr(iter_num)
        elif self.scheduler_type == 'step':
            return self._get_step_lr(iter_num)
        elif self.scheduler_type == 'constant':
            return self.base_lrs
        elif self.scheduler_type == 'poly':
            return self._get_poly_lr(iter_num)
        else:
            raise ValueError(f'Unknown scheduler type: {self.scheduler_type}')

    def _get_warmup_lr(self, iter_num):
        """Linear warmup"""
        alpha = iter_num / self.warmup_iters
        return [self.warmup_lr_init + (base_lr - self.warmup_lr_init) * alpha
                for base_lr in self.base_lrs]

    def _get_cosine_lr(self, iter_num):
        """Cosine learning rate decay"""
        if self.total_iters is None:
            raise ValueError('total_iters must be set for cosine scheduler')
        return [max(self.min_lr, base_lr * 0.5 * (1 + math.cos(math.pi * iter_num / self.total_iters)))
                for base_lr in self.base_lrs]

    def _get_linear_lr(self, iter_num):
        """Linear learning rate decay"""
        if self.total_iters is None:
            raise ValueError('total_iters must be set for linear scheduler')
        return [max(self.min_lr, base_lr * (1 - iter_num / self.total_iters))
                for base_lr in self.base_lrs]

    def _get_step_lr(self, iter_num):
        """Step learning rate decay"""
        decay_rate = 0.1
        decay_iters = 1000  # can be made configurable
        return [max(self.min_lr, base_lr * (decay_rate ** (iter_num // decay_iters)))
                for base_lr in self.base_lrs]

    def _get_poly_lr(self, iter_num):
        """Polynomial learning rate decay"""
        if self.total_iters is None:
            raise ValueError('total_iters must be set for poly scheduler')
        return [max(self.min_lr, base_lr * (1 - iter_num / self.total_iters) ** self.power)
                for base_lr in self.base_lrs]


# Example usage and visualization
def compare_lr_schedules():
    import matplotlib.pyplot as plt

    # Setup
    model = torch.nn.Linear(10, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    total_iters = 10000
    warmup_iters = 2000

    # Test different scheduling policies
    scheduler_types = ['cosine', 'linear', 'poly', 'step']
    plt.figure(figsize=(12, 6))

    for scheduler_type in scheduler_types:
        scheduler = WarmupIterLRScheduler(
            optimizer,
            warmup_iters=warmup_iters,
            scheduler_type=scheduler_type,
            total_iters=total_iters,
            warmup_lr_init=1e-6,
            power=2.0,  # for poly scheduler
            min_lr=1e-6
        )

        lrs = []
        for iter_num in range(total_iters):
            optimizer.step()
            scheduler.step()
            lrs.append(scheduler.get_last_lr()[0])

        plt.plot(lrs, label=scheduler_type)

    plt.xlabel('Iteration')
    plt.ylabel('Learning Rate')
    plt.title('Learning Rate Schedules Comparison')
    plt.legend()
    plt.grid(True)
    plt.show()


# Example of using poly scheduler in training
def train_with_poly_scheduler():
    # Setup
    model = torch.nn.Linear(10, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    # Calculate total iterations
    batch_size = 32
    dataset_size = 10000
    epochs = 10
    iters_per_epoch = dataset_size // batch_size
    total_iters = epochs * iters_per_epoch

    # Create scheduler with poly policy
    scheduler = WarmupIterLRScheduler(
        optimizer,
        warmup_iters=500,
        scheduler_type='poly',
        total_iters=total_iters,
        warmup_lr_init=1e-6,
        power=0.9,
        min_lr=1e-6
    )

    # Training loop
    iter_num = 0
    for epoch in range(epochs):
        for batch_idx in range(iters_per_epoch):
            # Your training code here

            # Update learning rate
            scheduler.step()

            # Print current learning rate
            if iter_num % 100 == 0:
                current_lr = scheduler.get_last_lr()[0]
                print(f'Iteration {iter_num}, LR: {current_lr:.6f}')

            iter_num += 1


if __name__ == "__main__":
    compare_lr_schedules()