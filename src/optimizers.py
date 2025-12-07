"""
Optimizers - Neural Network from Scratch
NumPy-only implementation of gradient descent optimizers.
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import List


class Optimizer(ABC):
    """Base class for optimizers."""

    def __init__(self, learning_rate: float = 0.01):
        self.learning_rate = learning_rate

    @abstractmethod
    def initialize(self, params: List[np.ndarray]):
        """Initialize optimizer state for given parameters."""
        pass

    @abstractmethod
    def step(self, params: List[np.ndarray], grads: List[np.ndarray]) -> List[np.ndarray]:
        """Perform one optimization step."""
        pass


class SGD(Optimizer):
    """Stochastic Gradient Descent optimizer."""

    def __init__(self, learning_rate: float = 0.01, weight_decay: float = 0.0):
        super().__init__(learning_rate)
        self.weight_decay = weight_decay

    def initialize(self, params: List[np.ndarray]):
        """No state to initialize for vanilla SGD."""
        pass

    def step(self, params: List[np.ndarray], grads: List[np.ndarray]) -> List[np.ndarray]:
        """Update parameters: param = param - lr * grad"""
        new_params = []
        for param, grad in zip(params, grads):
            # Add weight decay (L2 regularization)
            if self.weight_decay > 0:
                grad = grad + self.weight_decay * param
            new_param = param - self.learning_rate * grad
            new_params.append(new_param)
        return new_params


class SGDMomentum(Optimizer):
    """SGD with Momentum optimizer."""

    def __init__(
        self,
        learning_rate: float = 0.01,
        momentum: float = 0.9,
        weight_decay: float = 0.0
    ):
        super().__init__(learning_rate)
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.velocities = None

    def initialize(self, params: List[np.ndarray]):
        """Initialize velocity vectors."""
        self.velocities = [np.zeros_like(p) for p in params]

    def step(self, params: List[np.ndarray], grads: List[np.ndarray]) -> List[np.ndarray]:
        """Update with momentum: v = momentum * v + grad, param = param - lr * v"""
        if self.velocities is None:
            self.initialize(params)

        new_params = []
        for i, (param, grad) in enumerate(zip(params, grads)):
            # Add weight decay
            if self.weight_decay > 0:
                grad = grad + self.weight_decay * param

            # Update velocity
            self.velocities[i] = self.momentum * self.velocities[i] + grad

            # Update parameter
            new_param = param - self.learning_rate * self.velocities[i]
            new_params.append(new_param)

        return new_params


class RMSprop(Optimizer):
    """RMSprop optimizer - adapts learning rate based on recent gradients."""

    def __init__(
        self,
        learning_rate: float = 0.001,
        rho: float = 0.9,
        epsilon: float = 1e-8,
        weight_decay: float = 0.0
    ):
        super().__init__(learning_rate)
        self.rho = rho
        self.epsilon = epsilon
        self.weight_decay = weight_decay
        self.cache = None

    def initialize(self, params: List[np.ndarray]):
        """Initialize squared gradient cache."""
        self.cache = [np.zeros_like(p) for p in params]

    def step(self, params: List[np.ndarray], grads: List[np.ndarray]) -> List[np.ndarray]:
        """Update with adaptive learning rate."""
        if self.cache is None:
            self.initialize(params)

        new_params = []
        for i, (param, grad) in enumerate(zip(params, grads)):
            # Add weight decay
            if self.weight_decay > 0:
                grad = grad + self.weight_decay * param

            # Update cache (exponential moving average of squared gradients)
            self.cache[i] = self.rho * self.cache[i] + (1 - self.rho) * grad ** 2

            # Update parameter
            new_param = param - self.learning_rate * grad / (np.sqrt(self.cache[i]) + self.epsilon)
            new_params.append(new_param)

        return new_params


class Adam(Optimizer):
    """Adam optimizer - Adaptive Moment Estimation."""

    def __init__(
        self,
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
        weight_decay: float = 0.0
    ):
        super().__init__(learning_rate)
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.weight_decay = weight_decay
        self.m = None  # First moment (mean)
        self.v = None  # Second moment (variance)
        self.t = 0     # Time step

    def initialize(self, params: List[np.ndarray]):
        """Initialize moment estimates."""
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, params: List[np.ndarray], grads: List[np.ndarray]) -> List[np.ndarray]:
        """Update with Adam algorithm."""
        if self.m is None:
            self.initialize(params)

        self.t += 1

        new_params = []
        for i, (param, grad) in enumerate(zip(params, grads)):
            # AdamW style: apply weight decay directly to parameter
            if self.weight_decay > 0:
                param = param - self.learning_rate * self.weight_decay * param

            # Update biased first moment estimate
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grad

            # Update biased second moment estimate
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * grad ** 2

            # Bias correction
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)

            # Update parameter
            new_param = param - self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
            new_params.append(new_param)

        return new_params


class Adagrad(Optimizer):
    """Adagrad optimizer - adaptive learning rate per parameter."""

    def __init__(
        self,
        learning_rate: float = 0.01,
        epsilon: float = 1e-8
    ):
        super().__init__(learning_rate)
        self.epsilon = epsilon
        self.cache = None

    def initialize(self, params: List[np.ndarray]):
        """Initialize gradient accumulator."""
        self.cache = [np.zeros_like(p) for p in params]

    def step(self, params: List[np.ndarray], grads: List[np.ndarray]) -> List[np.ndarray]:
        """Update with accumulated gradients."""
        if self.cache is None:
            self.initialize(params)

        new_params = []
        for i, (param, grad) in enumerate(zip(params, grads)):
            # Accumulate squared gradients
            self.cache[i] += grad ** 2

            # Update parameter
            new_param = param - self.learning_rate * grad / (np.sqrt(self.cache[i]) + self.epsilon)
            new_params.append(new_param)

        return new_params


class AdaDelta(Optimizer):
    """AdaDelta optimizer - no learning rate needed."""

    def __init__(self, rho: float = 0.95, epsilon: float = 1e-6):
        super().__init__(learning_rate=1.0)  # Learning rate not used
        self.rho = rho
        self.epsilon = epsilon
        self.grad_cache = None
        self.delta_cache = None

    def initialize(self, params: List[np.ndarray]):
        """Initialize caches."""
        self.grad_cache = [np.zeros_like(p) for p in params]
        self.delta_cache = [np.zeros_like(p) for p in params]

    def step(self, params: List[np.ndarray], grads: List[np.ndarray]) -> List[np.ndarray]:
        """Update with AdaDelta algorithm."""
        if self.grad_cache is None:
            self.initialize(params)

        new_params = []
        for i, (param, grad) in enumerate(zip(params, grads)):
            # Accumulate gradient
            self.grad_cache[i] = self.rho * self.grad_cache[i] + (1 - self.rho) * grad ** 2

            # Compute update
            rms_grad = np.sqrt(self.grad_cache[i] + self.epsilon)
            rms_delta = np.sqrt(self.delta_cache[i] + self.epsilon)
            delta = -(rms_delta / rms_grad) * grad

            # Accumulate updates
            self.delta_cache[i] = self.rho * self.delta_cache[i] + (1 - self.rho) * delta ** 2

            # Update parameter
            new_param = param + delta
            new_params.append(new_param)

        return new_params


# Learning rate schedulers
class LearningRateScheduler(ABC):
    """Base class for learning rate schedulers."""

    @abstractmethod
    def get_lr(self, epoch: int) -> float:
        """Get learning rate for given epoch."""
        pass


class StepScheduler(LearningRateScheduler):
    """Step decay learning rate scheduler."""

    def __init__(self, initial_lr: float, step_size: int, gamma: float = 0.1):
        self.initial_lr = initial_lr
        self.step_size = step_size
        self.gamma = gamma

    def get_lr(self, epoch: int) -> float:
        """Decay learning rate every step_size epochs."""
        return self.initial_lr * (self.gamma ** (epoch // self.step_size))


class ExponentialScheduler(LearningRateScheduler):
    """Exponential decay learning rate scheduler."""

    def __init__(self, initial_lr: float, gamma: float = 0.95):
        self.initial_lr = initial_lr
        self.gamma = gamma

    def get_lr(self, epoch: int) -> float:
        """Exponentially decay learning rate."""
        return self.initial_lr * (self.gamma ** epoch)


class CosineScheduler(LearningRateScheduler):
    """Cosine annealing learning rate scheduler."""

    def __init__(self, initial_lr: float, T_max: int, eta_min: float = 0.0):
        self.initial_lr = initial_lr
        self.T_max = T_max
        self.eta_min = eta_min

    def get_lr(self, epoch: int) -> float:
        """Cosine annealing schedule."""
        return self.eta_min + (self.initial_lr - self.eta_min) * \
               (1 + np.cos(np.pi * epoch / self.T_max)) / 2


class WarmupScheduler(LearningRateScheduler):
    """Linear warmup scheduler."""

    def __init__(self, initial_lr: float, warmup_epochs: int, target_lr: float):
        self.initial_lr = initial_lr
        self.warmup_epochs = warmup_epochs
        self.target_lr = target_lr

    def get_lr(self, epoch: int) -> float:
        """Linear warmup to target learning rate."""
        if epoch < self.warmup_epochs:
            return self.initial_lr + (self.target_lr - self.initial_lr) * epoch / self.warmup_epochs
        return self.target_lr


# Factory functions
_OPTIMIZERS = {
    'sgd': SGD,
    'momentum': SGDMomentum,
    'sgd_momentum': SGDMomentum,
    'rmsprop': RMSprop,
    'adam': Adam,
    'adagrad': Adagrad,
    'adadelta': AdaDelta,
}


def get_optimizer(name: str, **kwargs) -> Optimizer:
    """Get optimizer by name."""
    name_lower = name.lower()
    if name_lower not in _OPTIMIZERS:
        raise ValueError(f"Unknown optimizer: {name}. Available: {list(_OPTIMIZERS.keys())}")
    return _OPTIMIZERS[name_lower](**kwargs)


def get_available_optimizers() -> list:
    """Get list of available optimizers."""
    return list(_OPTIMIZERS.keys())
