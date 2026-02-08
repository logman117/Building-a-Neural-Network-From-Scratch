# Project 09: Neural Network from Scratch

A complete feedforward neural network implementation using **only NumPy** - no deep learning frameworks. Demonstrates fundamental understanding of backpropagation, gradient descent, and neural network architecture.

## Results

| Dataset | Test Accuracy | Target | Status |
|---------|--------------|--------|--------|
| **MNIST** | **98.18%** | >97% | PASS |
| **Fashion-MNIST** | **89.01%** | >88% | PASS |

### Training Details

| Metric | MNIST | Fashion-MNIST |
|--------|-------|---------------|
| Training Time | 242s | 380s |
| Epochs | 28 (early stop) | 40 |
| Parameters | 567,434 | 575,050 |
| Batch Size | 128 | 128 |
| Optimizer | Adam | Adam |

---

## Why Build From Scratch?

Building a neural network without PyTorch/TensorFlow demonstrates:

1. **Deep understanding of backpropagation** - manually computing gradients for each layer
2. **Matrix calculus** - implementing the chain rule across layer compositions
3. **Numerical stability** - handling softmax overflow, log(0) in cross-entropy
4. **Optimization theory** - implementing Adam, momentum, learning rate schedules

---

## Architecture

### MNIST Model
```
Input (784) -> Dense(512) -> ReLU -> Dropout(0.2)
           -> Dense(256) -> ReLU -> Dropout(0.2)
           -> Dense(128) -> ReLU -> Dropout(0.1)
           -> Dense(10)  -> Softmax -> Output
```

### Fashion-MNIST Model
```
Input (784) -> Dense(512) -> ReLU -> Dropout(0.3)
           -> Dense(256) -> ReLU -> Dropout(0.3)
           -> Dense(128) -> ReLU -> Dropout(0.2)
           -> Dense(64)  -> ReLU
           -> Dense(10)  -> Softmax -> Output
```

---

## Implemented Components

### Activation Functions
| Function | Formula | Use Case |
|----------|---------|----------|
| ReLU | max(0, x) | Hidden layers |
| Leaky ReLU | max(ax, x) | Avoiding dead neurons |
| Sigmoid | 1/(1+e^-x) | Binary classification |
| Tanh | tanh(x) | Normalized outputs |
| Softmax | e^xi / sum(e^xj) | Multi-class output |
| Swish | x * sigmoid(x) | Smooth alternative to ReLU |

### Layers
- **Dense** - Fully connected with Xavier/He initialization
- **Dropout** - Inverted dropout with configurable rate
- **BatchNorm** - Batch normalization with learnable parameters
- **Flatten** - Reshape for CNN compatibility

### Loss Functions
- Mean Squared Error (MSE)
- Binary Cross-Entropy
- Categorical Cross-Entropy
- Softmax + Cross-Entropy (numerically stable)
- Sparse Cross-Entropy (integer labels)

### Optimizers
| Optimizer | Key Feature |
|-----------|-------------|
| SGD | Basic gradient descent |
| Momentum | Velocity accumulation |
| RMSprop | Adaptive learning rate |
| **Adam** | Momentum + RMSprop (best results) |
| Adagrad | Per-parameter learning rates |
| AdaDelta | No manual learning rate needed |

### Learning Rate Schedulers
- Step decay
- Exponential decay
- Cosine annealing
- Warmup

---

## Project Structure

```
09_neural_network_from_scratch/
|-- src/
|   |-- activations.py      # 9 activation functions
|   |-- layers.py           # Dense, Dropout, BatchNorm
|   |-- losses.py           # 7 loss functions
|   |-- optimizers.py       # 6 optimizers + schedulers
|   |-- network.py          # NeuralNetwork class
|   +-- utils.py            # Data loading (MNIST, Fashion-MNIST)
|-- tests/
|   |-- test_activations.py  # Forward/backward pass tests
|   |-- test_layers.py       # Layer computation tests
|   |-- test_losses.py       # Loss gradient tests
|   |-- test_optimizers.py   # Optimizer step tests
|   |-- test_network.py      # End-to-end training tests
|   +-- test_overfitting.py  # Overfitting prevention tests
|-- data/                    (gitignored)
|-- results/                 (gitignored)
|-- main.py                  # Training script
|-- requirements.txt
|-- .gitignore
|-- LICENSE
+-- README.md
```

---

## Quick Start

```bash
# Install dependencies (just NumPy and pytest)
pip install -r requirements.txt

# Run tests
pytest tests/ -v

# Train on MNIST and Fashion-MNIST
python main.py
```

---

## Testing

**134 tests** covering all components:

```bash
# Run all tests
pytest tests/ -v

# With coverage
pytest tests/ --cov=src --cov-report=term-missing
```

Tests verify:
- Forward pass outputs correct shapes
- Backward pass gradients match numerical approximation
- Optimizer updates decrease loss
- Full training converges on XOR problem

---

## Key Implementation Details

### Backpropagation
Each layer implements `forward()` and `backward()`:

```python
# Dense layer backward pass
def backward(self, grad_output):
    # Gradient w.r.t. weights: dL/dW = X^T @ dL/dY
    self.grad_weights = np.dot(self.input.T, grad_output)

    # Gradient w.r.t. bias: dL/db = sum(dL/dY)
    self.grad_bias = np.sum(grad_output, axis=0, keepdims=True)

    # Gradient w.r.t. input: dL/dX = dL/dY @ W^T
    return np.dot(grad_output, self.weights.T)
```

### Numerical Stability
```python
# Softmax: subtract max to prevent overflow
x_shifted = x - np.max(x, axis=-1, keepdims=True)
exp_x = np.exp(x_shifted)
return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

# Cross-entropy: clip predictions to avoid log(0)
y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
```

### Adam Optimizer
```python
# Update biased first moment (mean of gradients)
self.m = beta1 * self.m + (1 - beta1) * grad

# Update biased second moment (variance of gradients)
self.v = beta2 * self.v + (1 - beta2) * grad**2

# Bias correction (crucial for early steps)
m_hat = self.m / (1 - beta1**t)
v_hat = self.v / (1 - beta2**t)

# Update parameters
param = param - lr * m_hat / (sqrt(v_hat) + epsilon)
```

---

## Datasets

### MNIST
- 60,000 training / 10,000 test images
- 28x28 grayscale handwritten digits (0-9)
- Classic benchmark for neural networks

### Fashion-MNIST
- 60,000 training / 10,000 test images
- 28x28 grayscale clothing items (10 classes)
- More challenging than MNIST

---

## Skills Demonstrated

- **NumPy vectorization** - Efficient matrix operations
- **Calculus** - Chain rule, gradients, Jacobians
- **Software engineering** - TDD, modular design, clean APIs
- **ML fundamentals** - Regularization, initialization, optimization

---

## Overfitting Prevention

### Implemented Techniques
- Train/validation/test split (90/10 + holdout)
- Early stopping (patience=5, min_delta=0.001)
- Dropout regularization (0.1-0.3)
- L2 regularization in optimizers

### Results
- MNIST: Train ~99.2%, Test 98.18% (gap: ~1%)
- Fashion-MNIST: Train ~91%, Test 89.01% (gap: ~2%)
- Both within acceptable <10% gap

---

## References

- [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/) - Michael Nielsen
- [CS231n](https://cs231n.github.io/) - Stanford CNN course
- [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980) - Kingma & Ba

---

## Status: COMPLETED
