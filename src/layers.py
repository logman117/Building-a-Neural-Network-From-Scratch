"""
Neural Network Layers - Neural Network from Scratch
NumPy-only implementation of common neural network layers.
"""

import numpy as np
from abc import ABC, abstractmethod
from activations import get_activation


class Layer(ABC):
    """Base class for neural network layers."""

    def __init__(self):
        self.training = True

    @abstractmethod
    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass."""
        pass

    @abstractmethod
    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backward pass."""
        pass

    def get_params(self) -> dict:
        """Get layer parameters."""
        return {}

    def set_params(self, params: dict):
        """Set layer parameters."""
        pass


class Dense(Layer):
    """Fully connected (dense) layer: y = xW + b"""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        initialization: str = 'xavier',
        use_bias: bool = True
    ):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.use_bias = use_bias

        # Initialize weights
        if initialization == 'xavier':
            # Xavier/Glorot initialization
            std = np.sqrt(2.0 / (input_size + output_size))
            self.weights = np.random.randn(input_size, output_size) * std
        elif initialization == 'he':
            # He initialization (good for ReLU)
            std = np.sqrt(2.0 / input_size)
            self.weights = np.random.randn(input_size, output_size) * std
        else:
            # Random initialization
            self.weights = np.random.randn(input_size, output_size) * 0.01

        # Initialize bias
        if use_bias:
            self.bias = np.zeros((1, output_size))
        else:
            self.bias = None

        # Cached values for backward pass
        self.input = None
        self.grad_weights = None
        self.grad_bias = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass: y = xW + b"""
        self.input = x
        output = np.dot(x, self.weights)
        if self.use_bias:
            output += self.bias
        return output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        Backward pass.
        grad_output: gradient of loss w.r.t. layer output
        Returns: gradient of loss w.r.t. layer input
        """
        # Gradient w.r.t. weights: dL/dW = X^T @ dL/dY
        self.grad_weights = np.dot(self.input.T, grad_output)

        # Gradient w.r.t. bias: dL/db = sum(dL/dY, axis=0)
        if self.use_bias:
            self.grad_bias = np.sum(grad_output, axis=0, keepdims=True)

        # Gradient w.r.t. input: dL/dX = dL/dY @ W^T
        grad_input = np.dot(grad_output, self.weights.T)

        return grad_input

    def get_params(self) -> dict:
        """Get layer parameters."""
        params = {'weights': self.weights}
        if self.use_bias:
            params['bias'] = self.bias
        return params

    def set_params(self, params: dict):
        """Set layer parameters."""
        if 'weights' in params:
            self.weights = params['weights']
        if 'bias' in params and self.use_bias:
            self.bias = params['bias']


class Dropout(Layer):
    """Dropout regularization layer."""

    def __init__(self, rate: float = 0.5):
        super().__init__()
        self.rate = rate
        self.mask = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass with dropout."""
        if self.training:
            # Create dropout mask
            self.mask = (np.random.rand(*x.shape) > self.rate).astype(float)
            # Scale by 1/(1-rate) to maintain expected values
            scale = 1.0 / (1.0 - self.rate)
            return x * self.mask * scale
        else:
            return x

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backward pass uses same mask."""
        if self.training:
            scale = 1.0 / (1.0 - self.rate)
            return grad_output * self.mask * scale
        else:
            return grad_output


class BatchNorm(Layer):
    """Batch Normalization layer."""

    def __init__(
        self,
        num_features: int,
        momentum: float = 0.1,
        epsilon: float = 1e-5
    ):
        super().__init__()
        self.num_features = num_features
        self.momentum = momentum
        self.epsilon = epsilon

        # Learnable parameters
        self.gamma = np.ones((1, num_features))
        self.beta = np.zeros((1, num_features))

        # Running statistics for inference
        self.running_mean = np.zeros((1, num_features))
        self.running_var = np.ones((1, num_features))

        # Cached values for backward
        self.x_normalized = None
        self.std = None
        self.mean = None
        self.input = None

        # Gradients
        self.grad_gamma = None
        self.grad_beta = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass."""
        self.input = x

        if self.training:
            # Compute batch statistics
            self.mean = np.mean(x, axis=0, keepdims=True)
            var = np.var(x, axis=0, keepdims=True)
            self.std = np.sqrt(var + self.epsilon)

            # Normalize
            self.x_normalized = (x - self.mean) / self.std

            # Update running statistics
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * self.mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var
        else:
            # Use running statistics
            self.x_normalized = (x - self.running_mean) / np.sqrt(self.running_var + self.epsilon)

        # Scale and shift
        return self.gamma * self.x_normalized + self.beta

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backward pass."""
        batch_size = grad_output.shape[0]

        # Gradients for gamma and beta
        self.grad_gamma = np.sum(grad_output * self.x_normalized, axis=0, keepdims=True)
        self.grad_beta = np.sum(grad_output, axis=0, keepdims=True)

        # Gradient w.r.t. normalized input
        dx_normalized = grad_output * self.gamma

        # Gradient w.r.t. variance
        dvar = np.sum(dx_normalized * (self.input - self.mean) * -0.5 * (self.std ** -3), axis=0, keepdims=True)

        # Gradient w.r.t. mean
        dmean = np.sum(dx_normalized * -1.0 / self.std, axis=0, keepdims=True)
        dmean += dvar * np.mean(-2.0 * (self.input - self.mean), axis=0, keepdims=True)

        # Gradient w.r.t. input
        grad_input = dx_normalized / self.std
        grad_input += dvar * 2.0 * (self.input - self.mean) / batch_size
        grad_input += dmean / batch_size

        return grad_input

    def get_params(self) -> dict:
        """Get layer parameters."""
        return {
            'gamma': self.gamma,
            'beta': self.beta,
            'running_mean': self.running_mean,
            'running_var': self.running_var
        }

    def set_params(self, params: dict):
        """Set layer parameters."""
        if 'gamma' in params:
            self.gamma = params['gamma']
        if 'beta' in params:
            self.beta = params['beta']
        if 'running_mean' in params:
            self.running_mean = params['running_mean']
        if 'running_var' in params:
            self.running_var = params['running_var']


class Flatten(Layer):
    """Flatten layer - reshapes input to 2D (batch_size, features)."""

    def __init__(self):
        super().__init__()
        self.input_shape = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass - flatten all dimensions except batch."""
        self.input_shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backward pass - restore original shape."""
        return grad_output.reshape(self.input_shape)


class Activation(Layer):
    """Activation function as a layer."""

    def __init__(self, activation: str):
        super().__init__()
        self.activation_fn = get_activation(activation)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass."""
        return self.activation_fn.forward(x)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backward pass."""
        return self.activation_fn.backward(grad_output)


class LayerNorm(Layer):
    """Layer Normalization - normalizes across features for each sample."""

    def __init__(self, num_features: int, epsilon: float = 1e-5):
        super().__init__()
        self.num_features = num_features
        self.epsilon = epsilon

        # Learnable parameters
        self.gamma = np.ones((1, num_features))
        self.beta = np.zeros((1, num_features))

        # Cached values
        self.x_normalized = None
        self.std = None
        self.mean = None

        # Gradients
        self.grad_gamma = None
        self.grad_beta = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass."""
        self.mean = np.mean(x, axis=1, keepdims=True)
        var = np.var(x, axis=1, keepdims=True)
        self.std = np.sqrt(var + self.epsilon)

        self.x_normalized = (x - self.mean) / self.std

        return self.gamma * self.x_normalized + self.beta

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backward pass."""
        self.grad_gamma = np.sum(grad_output * self.x_normalized, axis=0, keepdims=True)
        self.grad_beta = np.sum(grad_output, axis=0, keepdims=True)

        dx_normalized = grad_output * self.gamma
        grad_input = dx_normalized / self.std

        return grad_input

    def get_params(self) -> dict:
        return {'gamma': self.gamma, 'beta': self.beta}

    def set_params(self, params: dict):
        if 'gamma' in params:
            self.gamma = params['gamma']
        if 'beta' in params:
            self.beta = params['beta']
