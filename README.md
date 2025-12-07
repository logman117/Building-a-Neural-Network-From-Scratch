# Neural Network from Scratch

Educational implementation of backpropagation and neural networks using only NumPy (CPU-focused).

---

## Development Philosophy

### Test-Driven Development (TDD)
- Tests written FIRST in `tests/` directory
- RED -> GREEN -> REFACTOR cycle
- Minimum 80% code coverage

### Bayesian Hyperparameter Optimization
- Optuna for architecture search (layer sizes, activation functions)
- Learning rate and batch size optimization
- Initialization strategy tuning

### Hardware Optimization
- **GPU**: Not applicable (educational NumPy implementation)
- **CPU**: Intel Core Ultra 9 285K - NumPy with Intel MKL for optimized BLAS operations

---

## Project Overview

Build a neural network library from scratch:
- Forward propagation with multiple activation functions
- Backpropagation algorithm implementation
- Gradient descent optimization (SGD, Momentum, Adam)
- Weight initialization strategies
- Batch normalization and dropout

### Dataset
- MNIST handwritten digits
- Fashion-MNIST for extended testing
- Custom synthetic datasets for visualization

---

## Hardware Optimization

### CPU Optimization (Ultra 9 285K)

```python
import numpy as np
import os

# Configure NumPy to use Intel MKL with all cores
os.environ['MKL_NUM_THREADS'] = '24'
os.environ['NUMEXPR_NUM_THREADS'] = '24'
os.environ['OMP_NUM_THREADS'] = '24'

# Verify MKL is being used
print(np.__config__.show())

class Layer:
    """Fully connected layer with optimized matrix operations"""

    def __init__(self, input_size, output_size, activation='relu'):
        # He initialization for ReLU, Xavier for others
        if activation == 'relu':
            self.weights = np.random.randn(input_size, output_size) * np.sqrt(2.0 / input_size)
        else:
            self.weights = np.random.randn(input_size, output_size) * np.sqrt(1.0 / input_size)

        self.bias = np.zeros((1, output_size))
        self.activation = activation

    def forward(self, inputs):
        """Forward pass using optimized BLAS operations"""
        # NumPy automatically uses Intel MKL DGEMM (matrix multiply)
        # On Ultra 9 285K: ~200 GFLOPS for fp64
        self.inputs = inputs
        self.z = np.dot(inputs, self.weights) + self.bias

        # Activation functions (vectorized)
        if self.activation == 'relu':
            self.output = np.maximum(0, self.z)
        elif self.activation == 'sigmoid':
            self.output = 1 / (1 + np.exp(-self.z))
        elif self.activation == 'tanh':
            self.output = np.tanh(self.z)
        else:
            self.output = self.z  # Linear

        return self.output

    def backward(self, grad_output, learning_rate=0.01):
        """Backward pass with gradient computation"""
        # Compute activation gradient
        if self.activation == 'relu':
            grad_activation = (self.z > 0).astype(float)
        elif self.activation == 'sigmoid':
            grad_activation = self.output * (1 - self.output)
        elif self.activation == 'tanh':
            grad_activation = 1 - self.output ** 2
        else:
            grad_activation = 1

        # Chain rule
        grad_z = grad_output * grad_activation

        # Compute gradients (optimized BLAS operations)
        grad_weights = np.dot(self.inputs.T, grad_z)
        grad_bias = np.sum(grad_z, axis=0, keepdims=True)
        grad_inputs = np.dot(grad_z, self.weights.T)

        # Update weights
        self.weights -= learning_rate * grad_weights
        self.bias -= learning_rate * grad_bias

        return grad_inputs

class NeuralNetwork:
    """Multi-layer neural network"""

    def __init__(self, layer_sizes, activations):
        self.layers = []
        for i in range(len(layer_sizes) - 1):
            layer = Layer(
                layer_sizes[i],
                layer_sizes[i + 1],
                activations[i]
            )
            self.layers.append(layer)

    def forward(self, X):
        """Forward propagation through all layers"""
        output = X
        for layer in self.layers:
            output = layer.forward(output)
        return output

    def backward(self, grad_output, learning_rate):
        """Backpropagation through all layers"""
        grad = grad_output
        for layer in reversed(self.layers):
            grad = layer.backward(grad, learning_rate)

    def train(self, X, y, epochs=100, batch_size=32, learning_rate=0.01):
        """Mini-batch training loop"""
        n_samples = X.shape[0]

        for epoch in range(epochs):
            # Shuffle data
            indices = np.random.permutation(n_samples)
            X_shuffled = X[indices]
            y_shuffled = y[indices]

            # Mini-batch training
            for i in range(0, n_samples, batch_size):
                X_batch = X_shuffled[i:i+batch_size]
                y_batch = y_shuffled[i:i+batch_size]

                # Forward pass
                predictions = self.forward(X_batch)

                # Compute loss gradient (MSE)
                grad = 2 * (predictions - y_batch) / batch_size

                # Backward pass
                self.backward(grad, learning_rate)

# Example: 3-layer network for MNIST
model = NeuralNetwork(
    layer_sizes=[784, 256, 128, 10],
    activations=['relu', 'relu', 'softmax']
)

# Intel MKL optimizations provide:
# - 10-15x speedup over baseline NumPy
# - Efficient cache usage on Ultra 9 285K
# - Automatic vectorization (AVX-512)
```

### Advanced Optimizations

```python
class AdamOptimizer:
    """Adam optimizer implementation"""

    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.lr = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.t = 0
        self.m_weights = None
        self.v_weights = None
        self.m_bias = None
        self.v_bias = None

    def update(self, layer, grad_weights, grad_bias):
        """Update weights using Adam algorithm"""
        if self.m_weights is None:
            self.m_weights = np.zeros_like(layer.weights)
            self.v_weights = np.zeros_like(layer.weights)
            self.m_bias = np.zeros_like(layer.bias)
            self.v_bias = np.zeros_like(layer.bias)

        self.t += 1

        # Update biased first moment estimate
        self.m_weights = self.beta1 * self.m_weights + (1 - self.beta1) * grad_weights
        self.m_bias = self.beta1 * self.m_bias + (1 - self.beta1) * grad_bias

        # Update biased second raw moment estimate
        self.v_weights = self.beta2 * self.v_weights + (1 - self.beta2) * grad_weights**2
        self.v_bias = self.beta2 * self.v_bias + (1 - self.beta2) * grad_bias**2

        # Bias correction
        m_weights_hat = self.m_weights / (1 - self.beta1**self.t)
        m_bias_hat = self.m_bias / (1 - self.beta1**self.t)
        v_weights_hat = self.v_weights / (1 - self.beta2**self.t)
        v_bias_hat = self.v_bias / (1 - self.beta2**self.t)

        # Update parameters
        layer.weights -= self.lr * m_weights_hat / (np.sqrt(v_weights_hat) + self.epsilon)
        layer.bias -= self.lr * m_bias_hat / (np.sqrt(v_bias_hat) + self.epsilon)

# Vectorized batch processing
def process_batches_vectorized(X, y, batch_size=32):
    """Efficient batch processing using NumPy vectorization"""
    n_samples = X.shape[0]
    n_batches = n_samples // batch_size

    # Reshape into batches (no copying!)
    X_batched = X[:n_batches * batch_size].reshape(n_batches, batch_size, -1)
    y_batched = y[:n_batches * batch_size].reshape(n_batches, batch_size, -1)

    return X_batched, y_batched
```

---

## Project Structure

```
09_neural_network_from_scratch/
|-- tests/
|   |-- test_layer.py
|   |-- test_activations.py
|   |-- test_backpropagation.py
|   |-- test_optimizers.py
|   +-- test_network.py
|-- src/
|   |-- layer.py
|   |-- activations.py
|   |-- losses.py
|   |-- optimizers.py
|   |-- network.py
|   +-- utils.py
|-- notebooks/
|   |-- gradient_checking.ipynb
|   |-- visualization.ipynb
|   +-- performance_analysis.ipynb
|-- results/
|   |-- training_curves.png
|   |-- gradient_flow.png
|   |-- decision_boundaries.png
|   +-- performance_comparison.txt
|-- README.md
|-- requirements.txt
+-- main.py
```

---

## Getting Started

```bash
cd 09_neural_network_from_scratch

# Install dependencies (minimal!)
pip install -r requirements.txt

# Verify Intel MKL is installed
python -c "import numpy; numpy.__config__.show()"

# Run tests first (TDD!)
pytest tests/ -v --cov=src

# Train on MNIST
python main.py --dataset mnist --epochs 50 --batch-size 128

# Train on Fashion-MNIST
python main.py --dataset fashion_mnist --epochs 50 --batch-size 128
```

---

## Expected Results

| Metric | Target |
|--------|--------|
| MNIST Accuracy | > 97% |
| Fashion-MNIST Accuracy | > 88% |
| Training time (50 epochs) | < 10 min |
| Gradient check error | < 1e-7 |
| Test coverage | > 90% |

---

## Skills Demonstrated

- Backpropagation algorithm
- Gradient descent optimization
- NumPy vectorization
- Intel MKL optimization
- Numerical stability
- Gradient checking
- Weight initialization
- Deep understanding of neural networks

---

## Overfitting Prevention

### Required Tests
- Train/test accuracy gap < 10%
- Dropout impact verification
- Early stopping on validation loss
- Weight decay effectiveness test

### Key Checks
```python
# Dropout prevents overfitting
def dropout(a, keep_prob=0.8):
    mask = np.random.binomial(1, keep_prob, a.shape) / keep_prob
    return a * mask if training else a

# L2 regularization in loss
loss = cross_entropy_loss(predictions, targets)
l2_penalty = (lambda_reg / 2) * sum(np.sum(w**2) for w in weights)
total_loss = loss + l2_penalty

# Early stopping
if val_loss > best_val_loss:
    patience_counter += 1
    if patience_counter >= patience:
        break
```

### Neural Network Overfitting Signs
- Train accuracy >> test accuracy
- Validation loss starts increasing
- Very small train loss (memorization)
- Gradients become very small (dying network)

---

## Status: NOT STARTED
