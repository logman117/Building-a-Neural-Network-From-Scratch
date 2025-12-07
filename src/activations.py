"""
Activation Functions - Neural Network from Scratch
NumPy-only implementation of common activation functions.
"""

import numpy as np
from abc import ABC, abstractmethod


class Activation(ABC):
    """Base class for activation functions."""

    @abstractmethod
    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass."""
        pass

    @abstractmethod
    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backward pass."""
        pass


class ReLU(Activation):
    """Rectified Linear Unit: f(x) = max(0, x)"""

    def __init__(self):
        self.input = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass: max(0, x)"""
        self.input = x
        return np.maximum(0, x)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backward pass: gradient is 1 where x > 0, else 0"""
        return grad_output * (self.input > 0).astype(float)


class LeakyReLU(Activation):
    """Leaky ReLU: f(x) = x if x > 0 else alpha * x"""

    def __init__(self, alpha: float = 0.01):
        self.alpha = alpha
        self.input = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass."""
        self.input = x
        return np.where(x > 0, x, self.alpha * x)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backward pass."""
        dx = np.where(self.input > 0, 1.0, self.alpha)
        return grad_output * dx


class Sigmoid(Activation):
    """Sigmoid: f(x) = 1 / (1 + exp(-x))"""

    def __init__(self):
        self.output = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass with numerical stability."""
        # Clip to avoid overflow
        x_clipped = np.clip(x, -500, 500)
        self.output = 1.0 / (1.0 + np.exp(-x_clipped))
        return self.output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backward pass: sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x))"""
        return grad_output * self.output * (1.0 - self.output)


class Tanh(Activation):
    """Hyperbolic tangent: f(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))"""

    def __init__(self):
        self.output = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass."""
        self.output = np.tanh(x)
        return self.output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backward pass: tanh'(x) = 1 - tanh(x)^2"""
        return grad_output * (1.0 - self.output ** 2)


class Softmax(Activation):
    """Softmax: f(x)_i = exp(x_i) / sum(exp(x_j))"""

    def __init__(self):
        self.output = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass with numerical stability."""
        # Subtract max for numerical stability
        x_shifted = x - np.max(x, axis=-1, keepdims=True)
        exp_x = np.exp(x_shifted)
        self.output = exp_x / np.sum(exp_x, axis=-1, keepdims=True)
        return self.output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        Backward pass for softmax.
        For softmax + cross-entropy, this simplifies to (y_pred - y_true).
        Here we compute the full Jacobian for standalone use.
        """
        # For batched input, compute per-sample
        batch_size = self.output.shape[0]
        grad_input = np.zeros_like(grad_output)

        for i in range(batch_size):
            s = self.output[i].reshape(-1, 1)
            jacobian = np.diagflat(s) - np.dot(s, s.T)
            grad_input[i] = np.dot(jacobian, grad_output[i])

        return grad_input


class Linear(Activation):
    """Linear (identity) activation: f(x) = x"""

    def __init__(self):
        pass

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass."""
        return x

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backward pass."""
        return grad_output


class ELU(Activation):
    """Exponential Linear Unit: f(x) = x if x > 0 else alpha * (exp(x) - 1)"""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.input = None
        self.output = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass."""
        self.input = x
        self.output = np.where(x > 0, x, self.alpha * (np.exp(x) - 1))
        return self.output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backward pass."""
        dx = np.where(self.input > 0, 1.0, self.output + self.alpha)
        return grad_output * dx


class SELU(Activation):
    """Scaled Exponential Linear Unit (self-normalizing)."""

    # Fixed constants for SELU
    ALPHA = 1.6732632423543772848170429916717
    SCALE = 1.0507009873554804934193349852946

    def __init__(self):
        self.input = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass."""
        self.input = x
        return self.SCALE * np.where(
            x > 0, x, self.ALPHA * (np.exp(x) - 1)
        )

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backward pass."""
        dx = self.SCALE * np.where(
            self.input > 0, 1.0, self.ALPHA * np.exp(self.input)
        )
        return grad_output * dx


class Swish(Activation):
    """Swish activation: f(x) = x * sigmoid(x)"""

    def __init__(self):
        self.input = None
        self.sigmoid_x = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass."""
        self.input = x
        x_clipped = np.clip(x, -500, 500)
        self.sigmoid_x = 1.0 / (1.0 + np.exp(-x_clipped))
        return x * self.sigmoid_x

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backward pass: swish'(x) = sigmoid(x) + x * sigmoid(x) * (1 - sigmoid(x))"""
        dx = self.sigmoid_x + self.input * self.sigmoid_x * (1 - self.sigmoid_x)
        return grad_output * dx


# Factory functions
_ACTIVATIONS = {
    'relu': ReLU,
    'leaky_relu': LeakyReLU,
    'sigmoid': Sigmoid,
    'tanh': Tanh,
    'softmax': Softmax,
    'linear': Linear,
    'elu': ELU,
    'selu': SELU,
    'swish': Swish,
}


def get_activation(name: str, **kwargs) -> Activation:
    """Get activation function by name."""
    name_lower = name.lower()
    if name_lower not in _ACTIVATIONS:
        raise ValueError(f"Unknown activation: {name}. Available: {list(_ACTIVATIONS.keys())}")
    return _ACTIVATIONS[name_lower](**kwargs)


def get_available_activations() -> list:
    """Get list of available activation functions."""
    return list(_ACTIVATIONS.keys())
