"""
Neural Network - Neural Network from Scratch
NumPy-only implementation of a feedforward neural network.
"""

import numpy as np
from typing import List, Tuple, Dict, Optional, Callable
from layers import Layer, Dense, Dropout, BatchNorm
from losses import get_loss, Loss
from optimizers import get_optimizer, Optimizer


def batch_generator(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate mini-batches from data."""
    n_samples = x.shape[0]
    indices = np.arange(n_samples)

    if shuffle:
        np.random.shuffle(indices)

    for start_idx in range(0, n_samples, batch_size):
        end_idx = min(start_idx + batch_size, n_samples)
        batch_indices = indices[start_idx:end_idx]
        yield x[batch_indices], y[batch_indices]


def compute_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute classification accuracy."""
    # If y_pred is probabilities, convert to class predictions
    if y_pred.ndim == 2:
        y_pred_classes = np.argmax(y_pred, axis=1)
    else:
        y_pred_classes = y_pred

    # If y_true is one-hot, convert to class labels
    if y_true.ndim == 2:
        y_true_classes = np.argmax(y_true, axis=1)
    else:
        y_true_classes = y_true

    return np.mean(y_pred_classes == y_true_classes)


class EarlyStopping:
    """Early stopping callback to stop training when loss stops improving."""

    def __init__(self, patience: int = 5, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = np.inf
        self.counter = 0
        self.should_stop = False

    def __call__(self, loss: float) -> bool:
        """Check if training should stop."""
        if loss < self.best_loss - self.min_delta:
            self.best_loss = loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


class NeuralNetwork:
    """Feedforward neural network."""

    def __init__(self):
        self.layers: List[Layer] = []
        self.optimizer: Optional[Optimizer] = None
        self.loss_fn: Optional[Loss] = None
        self.training = True

    def add(self, layer: Layer):
        """Add a layer to the network."""
        self.layers.append(layer)

    def compile(
        self,
        optimizer: str = 'adam',
        loss: str = 'cross_entropy',
        learning_rate: float = 0.001,
        **optimizer_kwargs
    ):
        """Compile the network with optimizer and loss function."""
        self.optimizer = get_optimizer(optimizer, learning_rate=learning_rate, **optimizer_kwargs)
        self.loss_fn = get_loss(loss)

        # Initialize optimizer with all parameters
        params = []
        for layer in self.layers:
            layer_params = layer.get_params()
            if 'weights' in layer_params:
                params.append(layer_params['weights'])
            if 'bias' in layer_params and layer_params['bias'] is not None:
                params.append(layer_params['bias'])
        self.optimizer.initialize(params)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass through all layers."""
        output = x
        for layer in self.layers:
            layer.training = self.training
            output = layer.forward(output)
        return output

    def backward(self, grad: np.ndarray):
        """Backward pass through all layers."""
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def _get_params_and_grads(self) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Get all parameters and their gradients."""
        params = []
        grads = []
        for layer in self.layers:
            if hasattr(layer, 'weights') and layer.weights is not None:
                params.append(layer.weights)
                grads.append(layer.grad_weights)
            if hasattr(layer, 'bias') and layer.bias is not None:
                params.append(layer.bias)
                grads.append(layer.grad_bias)
            # Handle BatchNorm parameters
            if hasattr(layer, 'gamma') and layer.gamma is not None:
                params.append(layer.gamma)
                grads.append(layer.grad_gamma)
            if hasattr(layer, 'beta') and layer.beta is not None:
                params.append(layer.beta)
                grads.append(layer.grad_beta)
        return params, grads

    def _update_params(self, new_params: List[np.ndarray]):
        """Update network parameters."""
        param_idx = 0
        for layer in self.layers:
            if hasattr(layer, 'weights') and layer.weights is not None:
                layer.weights = new_params[param_idx]
                param_idx += 1
            if hasattr(layer, 'bias') and layer.bias is not None:
                layer.bias = new_params[param_idx]
                param_idx += 1
            if hasattr(layer, 'gamma') and layer.gamma is not None:
                layer.gamma = new_params[param_idx]
                param_idx += 1
            if hasattr(layer, 'beta') and layer.beta is not None:
                layer.beta = new_params[param_idx]
                param_idx += 1

    def train_step(self, x: np.ndarray, y: np.ndarray) -> float:
        """Perform one training step."""
        self.training = True

        # Forward pass
        y_pred = self.forward(x)

        # Compute loss
        loss = self.loss_fn.forward(y_pred, y)

        # Backward pass
        grad = self.loss_fn.backward()
        self.backward(grad)

        # Update parameters
        params, grads = self._get_params_and_grads()
        new_params = self.optimizer.step(params, grads)
        self._update_params(new_params)

        return loss

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Make predictions (inference mode)."""
        self.training = False
        return self.forward(x)

    def predict_classes(self, x: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        probs = self.predict(x)
        return np.argmax(probs, axis=1)

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = 10,
        batch_size: int = 32,
        validation_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        callbacks: Optional[List] = None,
        verbose: bool = True
    ) -> Dict[str, List[float]]:
        """Train the network."""
        history = {'loss': [], 'accuracy': []}
        if validation_data is not None:
            history['val_loss'] = []
            history['val_accuracy'] = []

        callbacks = callbacks or []

        for epoch in range(epochs):
            # Training
            epoch_losses = []
            epoch_correct = 0
            epoch_total = 0

            for x_batch, y_batch in batch_generator(x_train, y_train, batch_size):
                loss = self.train_step(x_batch, y_batch)
                epoch_losses.append(loss)

                # Track accuracy
                y_pred = self.predict(x_batch)
                if y_batch.ndim == 2:
                    epoch_correct += np.sum(np.argmax(y_pred, axis=1) == np.argmax(y_batch, axis=1))
                else:
                    epoch_correct += np.sum(np.argmax(y_pred, axis=1) == y_batch)
                epoch_total += len(y_batch)

            avg_loss = np.mean(epoch_losses)
            avg_accuracy = epoch_correct / epoch_total
            history['loss'].append(avg_loss)
            history['accuracy'].append(avg_accuracy)

            # Validation
            if validation_data is not None:
                val_loss, val_accuracy = self.evaluate(validation_data[0], validation_data[1])
                history['val_loss'].append(val_loss)
                history['val_accuracy'].append(val_accuracy)

            # Logging
            if verbose:
                log_msg = f"Epoch {epoch + 1}/{epochs} - loss: {avg_loss:.4f} - accuracy: {avg_accuracy:.4f}"
                if validation_data is not None:
                    log_msg += f" - val_loss: {val_loss:.4f} - val_accuracy: {val_accuracy:.4f}"
                print(log_msg)

            # Callbacks
            should_stop = False
            for callback in callbacks:
                if isinstance(callback, EarlyStopping):
                    if callback(avg_loss):
                        should_stop = True
                        if verbose:
                            print(f"Early stopping at epoch {epoch + 1}")
                        break

            if should_stop:
                break

        return history

    def evaluate(self, x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        """Evaluate the network."""
        self.training = False

        y_pred = self.forward(x)
        loss = self.loss_fn.forward(y_pred, y)
        accuracy = compute_accuracy(y, y_pred)

        return loss, accuracy

    def save(self, path: str):
        """Save network weights to file."""
        weights = {}
        for i, layer in enumerate(self.layers):
            layer_params = layer.get_params()
            for key, value in layer_params.items():
                weights[f'layer_{i}_{key}'] = value
        np.savez(path, **weights)

    @classmethod
    def load(cls, path: str) -> 'NeuralNetwork':
        """Load network weights from file."""
        data = np.load(path)

        # Create network (architecture must be recreated separately)
        nn = cls()

        # We need to know the architecture to properly load
        # This is a simplified version - in practice, save architecture too
        return nn

    def summary(self):
        """Print network summary."""
        print("=" * 60)
        print("Neural Network Summary")
        print("=" * 60)

        total_params = 0
        for i, layer in enumerate(self.layers):
            layer_params = layer.get_params()
            layer_total = 0
            for key, value in layer_params.items():
                if value is not None:
                    layer_total += value.size

            layer_name = layer.__class__.__name__
            if hasattr(layer, 'input_size'):
                shape = f"({layer.input_size}, {layer.output_size})"
            else:
                shape = ""

            print(f"Layer {i + 1}: {layer_name:20} {shape:20} Params: {layer_total}")
            total_params += layer_total

        print("=" * 60)
        print(f"Total Parameters: {total_params:,}")
        print("=" * 60)


class Sequential(NeuralNetwork):
    """Sequential neural network (alias for NeuralNetwork)."""

    def __init__(self, layers: Optional[List[Layer]] = None):
        super().__init__()
        if layers:
            for layer in layers:
                self.add(layer)
