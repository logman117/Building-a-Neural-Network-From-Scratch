"""
Loss Functions - Neural Network from Scratch
NumPy-only implementation of common loss functions.
"""

import numpy as np
from abc import ABC, abstractmethod


class Loss(ABC):
    """Base class for loss functions."""

    @abstractmethod
    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """Compute loss."""
        pass

    @abstractmethod
    def backward(self) -> np.ndarray:
        """Compute gradient of loss w.r.t. predictions."""
        pass


class MSELoss(Loss):
    """Mean Squared Error loss: L = mean((y_pred - y_true)^2)"""

    def __init__(self):
        self.y_pred = None
        self.y_true = None

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """Compute MSE loss."""
        self.y_pred = y_pred
        self.y_true = y_true
        return np.mean((y_pred - y_true) ** 2)

    def backward(self) -> np.ndarray:
        """Gradient: 2 * (y_pred - y_true) / n"""
        n = self.y_pred.shape[0]
        return 2 * (self.y_pred - self.y_true) / n


class BinaryCrossEntropyLoss(Loss):
    """Binary Cross Entropy loss for binary classification."""

    def __init__(self, epsilon: float = 1e-7):
        self.epsilon = epsilon
        self.y_pred = None
        self.y_true = None

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """Compute BCE loss."""
        self.y_pred = np.clip(y_pred, self.epsilon, 1 - self.epsilon)
        self.y_true = y_true

        loss = -np.mean(
            y_true * np.log(self.y_pred) +
            (1 - y_true) * np.log(1 - self.y_pred)
        )
        return loss

    def backward(self) -> np.ndarray:
        """Gradient of BCE."""
        n = self.y_pred.shape[0]
        return (
            (-self.y_true / self.y_pred) +
            ((1 - self.y_true) / (1 - self.y_pred))
        ) / n


class CrossEntropyLoss(Loss):
    """Cross Entropy loss for multi-class classification."""

    def __init__(self, epsilon: float = 1e-7):
        self.epsilon = epsilon
        self.y_pred = None
        self.y_true = None

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """
        Compute cross entropy loss.
        y_pred: probabilities (after softmax)
        y_true: one-hot encoded labels
        """
        self.y_pred = np.clip(y_pred, self.epsilon, 1 - self.epsilon)
        self.y_true = y_true

        # Cross entropy: -sum(y_true * log(y_pred))
        n = y_pred.shape[0]
        loss = -np.sum(y_true * np.log(self.y_pred)) / n
        return loss

    def backward(self) -> np.ndarray:
        """
        Gradient of cross entropy.
        For softmax + cross entropy, simplifies to (y_pred - y_true).
        """
        n = self.y_pred.shape[0]
        return (self.y_pred - self.y_true) / n


class SoftmaxCrossEntropyLoss(Loss):
    """
    Combined Softmax + Cross Entropy loss.
    More numerically stable than separate softmax and cross entropy.
    """

    def __init__(self, epsilon: float = 1e-7):
        self.epsilon = epsilon
        self.y_pred = None  # Softmax output
        self.y_true = None
        self.logits = None

    def forward(self, logits: np.ndarray, y_true: np.ndarray) -> float:
        """
        Compute softmax cross entropy loss.
        logits: raw model outputs (before softmax)
        y_true: one-hot encoded labels
        """
        self.logits = logits
        self.y_true = y_true

        # Stable softmax
        logits_shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exp_logits = np.exp(logits_shifted)
        self.y_pred = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)

        # Cross entropy
        n = logits.shape[0]
        loss = -np.sum(y_true * np.log(self.y_pred + self.epsilon)) / n
        return loss

    def backward(self) -> np.ndarray:
        """Gradient: softmax(logits) - y_true"""
        n = self.y_pred.shape[0]
        return (self.y_pred - self.y_true) / n


class SparseCrossEntropyLoss(Loss):
    """
    Cross Entropy loss with integer labels (not one-hot).
    """

    def __init__(self, epsilon: float = 1e-7):
        self.epsilon = epsilon
        self.y_pred = None
        self.y_true = None

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """
        Compute sparse cross entropy loss.
        y_pred: probabilities (after softmax)
        y_true: integer class labels
        """
        self.y_pred = np.clip(y_pred, self.epsilon, 1 - self.epsilon)
        self.y_true = y_true

        n = y_pred.shape[0]
        # Select the probabilities for the correct classes
        correct_probs = self.y_pred[np.arange(n), y_true.astype(int)]
        loss = -np.mean(np.log(correct_probs))
        return loss

    def backward(self) -> np.ndarray:
        """Gradient of sparse cross entropy."""
        n = self.y_pred.shape[0]
        num_classes = self.y_pred.shape[1]

        # Convert to one-hot for gradient computation
        y_true_onehot = np.zeros_like(self.y_pred)
        y_true_onehot[np.arange(n), self.y_true.astype(int)] = 1

        return (self.y_pred - y_true_onehot) / n


class HuberLoss(Loss):
    """
    Huber loss - combines MSE and MAE.
    Less sensitive to outliers than MSE.
    """

    def __init__(self, delta: float = 1.0):
        self.delta = delta
        self.y_pred = None
        self.y_true = None

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """Compute Huber loss."""
        self.y_pred = y_pred
        self.y_true = y_true

        diff = y_pred - y_true
        abs_diff = np.abs(diff)

        # Quadratic for small errors, linear for large errors
        loss = np.where(
            abs_diff <= self.delta,
            0.5 * diff ** 2,
            self.delta * abs_diff - 0.5 * self.delta ** 2
        )
        return np.mean(loss)

    def backward(self) -> np.ndarray:
        """Gradient of Huber loss."""
        n = self.y_pred.shape[0]
        diff = self.y_pred - self.y_true
        abs_diff = np.abs(diff)

        grad = np.where(
            abs_diff <= self.delta,
            diff,
            self.delta * np.sign(diff)
        )
        return grad / n


class HingeLoss(Loss):
    """Hinge loss for SVM-style classification."""

    def __init__(self):
        self.y_pred = None
        self.y_true = None

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """
        Compute hinge loss.
        y_true should be -1 or 1.
        """
        self.y_pred = y_pred
        self.y_true = y_true

        margins = 1 - y_true * y_pred
        loss = np.mean(np.maximum(0, margins))
        return loss

    def backward(self) -> np.ndarray:
        """Gradient of hinge loss."""
        n = self.y_pred.shape[0]
        margins = 1 - self.y_true * self.y_pred
        grad = np.where(margins > 0, -self.y_true, 0)
        return grad / n


# Factory functions
_LOSSES = {
    'mse': MSELoss,
    'mean_squared_error': MSELoss,
    'binary_cross_entropy': BinaryCrossEntropyLoss,
    'bce': BinaryCrossEntropyLoss,
    'cross_entropy': CrossEntropyLoss,
    'categorical_crossentropy': CrossEntropyLoss,
    'softmax_cross_entropy': SoftmaxCrossEntropyLoss,
    'sparse_cross_entropy': SparseCrossEntropyLoss,
    'sparse_categorical_crossentropy': SparseCrossEntropyLoss,
    'huber': HuberLoss,
    'hinge': HingeLoss,
}


def get_loss(name: str, **kwargs) -> Loss:
    """Get loss function by name."""
    name_lower = name.lower()
    if name_lower not in _LOSSES:
        raise ValueError(f"Unknown loss: {name}. Available: {list(_LOSSES.keys())}")
    return _LOSSES[name_lower](**kwargs)


def get_available_losses() -> list:
    """Get list of available loss functions."""
    return list(set(_LOSSES.keys()))
