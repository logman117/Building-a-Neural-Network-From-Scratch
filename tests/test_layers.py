"""
TDD Tests for Layers - Neural Network from Scratch
Tests written FIRST before implementation (RED phase)
"""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestDenseLayer:
    """Tests for Dense (fully connected) layer."""

    def test_dense_creation(self):
        """Test creating a Dense layer."""
        from layers import Dense

        layer = Dense(input_size=10, output_size=5)

        assert layer is not None
        assert layer.input_size == 10
        assert layer.output_size == 5

    def test_dense_weight_shape(self):
        """Test Dense layer weight matrix shape."""
        from layers import Dense

        layer = Dense(input_size=10, output_size=5)

        assert layer.weights.shape == (10, 5)

    def test_dense_bias_shape(self):
        """Test Dense layer bias vector shape."""
        from layers import Dense

        layer = Dense(input_size=10, output_size=5)

        assert layer.bias.shape == (1, 5)

    def test_dense_forward_output_shape(self):
        """Test Dense forward pass output shape."""
        from layers import Dense

        layer = Dense(input_size=10, output_size=5)
        x = np.random.randn(32, 10)  # batch_size=32

        output = layer.forward(x)

        assert output.shape == (32, 5)

    def test_dense_forward_computation(self):
        """Test Dense forward pass is y = xW + b."""
        from layers import Dense

        layer = Dense(input_size=2, output_size=2)
        # Set known weights and bias
        layer.weights = np.array([[1.0, 0.0], [0.0, 1.0]])
        layer.bias = np.array([[1.0, 2.0]])

        x = np.array([[1.0, 2.0]])
        output = layer.forward(x)

        expected = np.array([[2.0, 4.0]])  # [1,2] @ I + [1,2] = [2,4]
        np.testing.assert_array_almost_equal(output, expected)

    def test_dense_backward_grad_input_shape(self):
        """Test Dense backward pass gradient input shape."""
        from layers import Dense

        layer = Dense(input_size=10, output_size=5)
        x = np.random.randn(32, 10)
        layer.forward(x)

        grad_output = np.random.randn(32, 5)
        grad_input = layer.backward(grad_output)

        assert grad_input.shape == (32, 10)

    def test_dense_backward_weight_grad_shape(self):
        """Test Dense backward pass stores weight gradients."""
        from layers import Dense

        layer = Dense(input_size=10, output_size=5)
        x = np.random.randn(32, 10)
        layer.forward(x)

        grad_output = np.random.randn(32, 5)
        layer.backward(grad_output)

        assert layer.grad_weights.shape == (10, 5)

    def test_dense_backward_bias_grad_shape(self):
        """Test Dense backward pass stores bias gradients."""
        from layers import Dense

        layer = Dense(input_size=10, output_size=5)
        x = np.random.randn(32, 10)
        layer.forward(x)

        grad_output = np.random.randn(32, 5)
        layer.backward(grad_output)

        assert layer.grad_bias.shape == (1, 5)

    def test_dense_weight_initialization_xavier(self):
        """Test Xavier/Glorot weight initialization."""
        from layers import Dense

        layer = Dense(input_size=100, output_size=50, initialization='xavier')

        # Xavier: var = 2 / (fan_in + fan_out)
        expected_std = np.sqrt(2.0 / (100 + 50))
        actual_std = np.std(layer.weights)

        assert actual_std == pytest.approx(expected_std, rel=0.3)

    def test_dense_weight_initialization_he(self):
        """Test He weight initialization."""
        from layers import Dense

        layer = Dense(input_size=100, output_size=50, initialization='he')

        # He: var = 2 / fan_in
        expected_std = np.sqrt(2.0 / 100)
        actual_std = np.std(layer.weights)

        assert actual_std == pytest.approx(expected_std, rel=0.3)

    def test_dense_no_bias(self):
        """Test Dense layer without bias."""
        from layers import Dense

        layer = Dense(input_size=10, output_size=5, use_bias=False)

        assert layer.bias is None or np.all(layer.bias == 0)

    def test_dense_get_params(self):
        """Test getting layer parameters."""
        from layers import Dense

        layer = Dense(input_size=10, output_size=5)
        params = layer.get_params()

        assert 'weights' in params
        assert 'bias' in params

    def test_dense_set_params(self):
        """Test setting layer parameters."""
        from layers import Dense

        layer = Dense(input_size=10, output_size=5)
        new_weights = np.ones((10, 5))
        new_bias = np.ones((1, 5))

        layer.set_params({'weights': new_weights, 'bias': new_bias})

        np.testing.assert_array_equal(layer.weights, new_weights)
        np.testing.assert_array_equal(layer.bias, new_bias)


class TestDropoutLayer:
    """Tests for Dropout regularization layer."""

    def test_dropout_creation(self):
        """Test creating Dropout layer."""
        from layers import Dropout

        dropout = Dropout(rate=0.5)

        assert dropout is not None
        assert dropout.rate == 0.5

    def test_dropout_training_mode(self):
        """Test Dropout zeros out ~rate fraction during training."""
        from layers import Dropout

        np.random.seed(42)
        dropout = Dropout(rate=0.5)
        dropout.training = True

        x = np.ones((1000, 100))
        output = dropout.forward(x)

        # About 50% should be zeroed out
        zero_fraction = np.mean(output == 0)
        assert zero_fraction == pytest.approx(0.5, abs=0.1)

    def test_dropout_inference_mode(self):
        """Test Dropout passes through during inference."""
        from layers import Dropout

        dropout = Dropout(rate=0.5)
        dropout.training = False

        x = np.ones((100, 100))
        output = dropout.forward(x)

        # Nothing should be zeroed during inference
        np.testing.assert_array_equal(output, x)

    def test_dropout_backward(self):
        """Test Dropout backward pass uses same mask."""
        from layers import Dropout

        np.random.seed(42)
        dropout = Dropout(rate=0.5)
        dropout.training = True

        x = np.ones((10, 10))
        output = dropout.forward(x)

        grad_output = np.ones((10, 10))
        grad_input = dropout.backward(grad_output)

        # Gradient should be zero where output was zero
        assert np.allclose(grad_input == 0, output == 0)

    def test_dropout_scale(self):
        """Test Dropout scales by 1/(1-rate) during training."""
        from layers import Dropout

        np.random.seed(42)
        dropout = Dropout(rate=0.5)
        dropout.training = True

        x = np.ones((10000, 100))
        output = dropout.forward(x)

        # Mean of non-zero values should be ~2 (scaled by 1/0.5)
        non_zero_mean = np.mean(output[output > 0])
        assert non_zero_mean == pytest.approx(2.0, rel=0.1)


class TestBatchNormLayer:
    """Tests for Batch Normalization layer."""

    def test_batchnorm_creation(self):
        """Test creating BatchNorm layer."""
        from layers import BatchNorm

        bn = BatchNorm(num_features=64)

        assert bn is not None
        assert bn.num_features == 64

    def test_batchnorm_forward_shape(self):
        """Test BatchNorm forward output shape."""
        from layers import BatchNorm

        bn = BatchNorm(num_features=64)
        x = np.random.randn(32, 64)

        output = bn.forward(x)

        assert output.shape == (32, 64)

    def test_batchnorm_normalizes(self):
        """Test BatchNorm output has ~zero mean and ~unit variance."""
        from layers import BatchNorm

        bn = BatchNorm(num_features=64)
        bn.training = True

        x = np.random.randn(1000, 64) * 10 + 5  # mean=5, std=10
        output = bn.forward(x)

        # After normalization, should have ~0 mean and ~1 std per feature
        assert np.abs(np.mean(output)) < 0.1
        assert np.abs(np.std(output) - 1.0) < 0.1

    def test_batchnorm_gamma_beta(self):
        """Test BatchNorm learnable gamma and beta parameters."""
        from layers import BatchNorm

        bn = BatchNorm(num_features=64)

        assert bn.gamma.shape == (1, 64)
        assert bn.beta.shape == (1, 64)

    def test_batchnorm_backward_shape(self):
        """Test BatchNorm backward gradient shape."""
        from layers import BatchNorm

        bn = BatchNorm(num_features=64)
        bn.training = True

        x = np.random.randn(32, 64)
        bn.forward(x)

        grad_output = np.random.randn(32, 64)
        grad_input = bn.backward(grad_output)

        assert grad_input.shape == (32, 64)


class TestFlatten:
    """Tests for Flatten layer."""

    def test_flatten_forward(self):
        """Test Flatten forward pass."""
        from layers import Flatten

        flatten = Flatten()
        x = np.random.randn(32, 28, 28)  # batch of 28x28 images

        output = flatten.forward(x)

        assert output.shape == (32, 784)

    def test_flatten_backward(self):
        """Test Flatten backward pass restores shape."""
        from layers import Flatten

        flatten = Flatten()
        x = np.random.randn(32, 28, 28)
        flatten.forward(x)

        grad_output = np.random.randn(32, 784)
        grad_input = flatten.backward(grad_output)

        assert grad_input.shape == (32, 28, 28)


class TestActivationLayer:
    """Tests for Activation as a layer wrapper."""

    def test_activation_layer_relu(self):
        """Test ReLU as a layer."""
        from layers import Activation

        layer = Activation('relu')
        x = np.array([[-1.0, 0.0, 1.0]])

        output = layer.forward(x)

        expected = np.array([[0.0, 0.0, 1.0]])
        np.testing.assert_array_equal(output, expected)

    def test_activation_layer_backward(self):
        """Test Activation layer backward pass."""
        from layers import Activation

        layer = Activation('relu')
        x = np.array([[-1.0, 0.0, 1.0, 2.0]])
        layer.forward(x)

        grad_output = np.ones_like(x)
        grad_input = layer.backward(grad_output)

        expected = np.array([[0.0, 0.0, 1.0, 1.0]])
        np.testing.assert_array_equal(grad_input, expected)
