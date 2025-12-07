"""
TDD Tests for Loss Functions - Neural Network from Scratch
Tests written FIRST before implementation (RED phase)
"""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestMSELoss:
    """Tests for Mean Squared Error loss."""

    def test_mse_perfect_prediction(self):
        """Test MSE is 0 for perfect predictions."""
        from losses import MSELoss

        mse = MSELoss()
        y_true = np.array([[1.0, 0.0, 0.0]])
        y_pred = np.array([[1.0, 0.0, 0.0]])

        loss = mse.forward(y_pred, y_true)

        assert loss == pytest.approx(0.0, abs=1e-6)

    def test_mse_known_value(self):
        """Test MSE with known value."""
        from losses import MSELoss

        mse = MSELoss()
        y_true = np.array([[0.0]])
        y_pred = np.array([[1.0]])

        loss = mse.forward(y_pred, y_true)

        # MSE = mean((1-0)^2) = 1.0
        assert loss == pytest.approx(1.0, rel=1e-6)

    def test_mse_batch(self):
        """Test MSE with batch of samples."""
        from losses import MSELoss

        mse = MSELoss()
        y_true = np.array([[0.0], [0.0]])
        y_pred = np.array([[1.0], [2.0]])

        loss = mse.forward(y_pred, y_true)

        # MSE = mean(1^2 + 2^2) / 2 = (1 + 4) / 2 = 2.5
        assert loss == pytest.approx(2.5, rel=1e-6)

    def test_mse_backward_shape(self):
        """Test MSE backward gradient shape."""
        from losses import MSELoss

        mse = MSELoss()
        y_true = np.array([[1.0, 0.0, 0.0]])
        y_pred = np.array([[0.5, 0.3, 0.2]])

        mse.forward(y_pred, y_true)
        grad = mse.backward()

        assert grad.shape == y_pred.shape

    def test_mse_backward_value(self):
        """Test MSE backward gradient value."""
        from losses import MSELoss

        mse = MSELoss()
        y_true = np.array([[0.0]])
        y_pred = np.array([[1.0]])

        mse.forward(y_pred, y_true)
        grad = mse.backward()

        # d/dy_pred of (y_pred - y_true)^2 = 2 * (y_pred - y_true) / n
        expected = 2.0 * (1.0 - 0.0) / 1  # = 2.0
        assert grad[0, 0] == pytest.approx(expected, rel=1e-6)


class TestBinaryCrossEntropyLoss:
    """Tests for Binary Cross Entropy loss."""

    def test_bce_perfect_prediction(self):
        """Test BCE with perfect predictions."""
        from losses import BinaryCrossEntropyLoss

        bce = BinaryCrossEntropyLoss()
        y_true = np.array([[1.0]])
        y_pred = np.array([[0.999]])  # Close to 1 but not exactly (avoids log(0))

        loss = bce.forward(y_pred, y_true)

        assert loss < 0.01  # Should be very small

    def test_bce_wrong_prediction(self):
        """Test BCE penalizes wrong predictions."""
        from losses import BinaryCrossEntropyLoss

        bce = BinaryCrossEntropyLoss()
        y_true = np.array([[1.0]])
        y_pred = np.array([[0.001]])  # Wrong prediction

        loss = bce.forward(y_pred, y_true)

        assert loss > 5.0  # Should be large

    def test_bce_known_value(self):
        """Test BCE with known value."""
        from losses import BinaryCrossEntropyLoss

        bce = BinaryCrossEntropyLoss()
        y_true = np.array([[1.0]])
        y_pred = np.array([[0.5]])

        loss = bce.forward(y_pred, y_true)

        # BCE = -log(0.5) = 0.693...
        expected = -np.log(0.5)
        assert loss == pytest.approx(expected, rel=1e-6)

    def test_bce_numerical_stability(self):
        """Test BCE doesn't overflow with extreme predictions."""
        from losses import BinaryCrossEntropyLoss

        bce = BinaryCrossEntropyLoss()
        y_true = np.array([[1.0, 0.0]])
        y_pred = np.array([[0.0, 1.0]])  # Extreme wrong predictions

        loss = bce.forward(y_pred, y_true)

        assert not np.isnan(loss)
        assert not np.isinf(loss)

    def test_bce_backward_shape(self):
        """Test BCE backward gradient shape."""
        from losses import BinaryCrossEntropyLoss

        bce = BinaryCrossEntropyLoss()
        y_true = np.array([[1.0, 0.0]])
        y_pred = np.array([[0.7, 0.3]])

        bce.forward(y_pred, y_true)
        grad = bce.backward()

        assert grad.shape == y_pred.shape


class TestCrossEntropyLoss:
    """Tests for Cross Entropy loss (for multi-class classification)."""

    def test_ce_perfect_prediction(self):
        """Test CE with perfect one-hot prediction."""
        from losses import CrossEntropyLoss

        ce = CrossEntropyLoss()
        y_true = np.array([[1.0, 0.0, 0.0]])
        y_pred = np.array([[0.99, 0.005, 0.005]])

        loss = ce.forward(y_pred, y_true)

        assert loss < 0.02  # Should be very small

    def test_ce_uniform_prediction(self):
        """Test CE with uniform prediction."""
        from losses import CrossEntropyLoss

        ce = CrossEntropyLoss()
        y_true = np.array([[1.0, 0.0, 0.0]])
        y_pred = np.array([[1/3, 1/3, 1/3]])

        loss = ce.forward(y_pred, y_true)

        # CE = -log(1/3) = log(3) ≈ 1.099
        expected = np.log(3)
        assert loss == pytest.approx(expected, rel=1e-2)

    def test_ce_batch(self):
        """Test CE with batch of samples."""
        from losses import CrossEntropyLoss

        ce = CrossEntropyLoss()
        y_true = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ])
        y_pred = np.array([
            [0.9, 0.05, 0.05],
            [0.1, 0.8, 0.1]
        ])

        loss = ce.forward(y_pred, y_true)

        assert loss > 0  # Should be positive

    def test_ce_numerical_stability(self):
        """Test CE doesn't overflow with zero predictions."""
        from losses import CrossEntropyLoss

        ce = CrossEntropyLoss()
        y_true = np.array([[1.0, 0.0, 0.0]])
        y_pred = np.array([[0.0, 0.5, 0.5]])  # Zero for correct class

        loss = ce.forward(y_pred, y_true)

        assert not np.isnan(loss)
        assert not np.isinf(loss)

    def test_ce_backward_shape(self):
        """Test CE backward gradient shape."""
        from losses import CrossEntropyLoss

        ce = CrossEntropyLoss()
        y_true = np.array([[1.0, 0.0, 0.0]])
        y_pred = np.array([[0.7, 0.2, 0.1]])

        ce.forward(y_pred, y_true)
        grad = ce.backward()

        assert grad.shape == y_pred.shape

    def test_ce_backward_value(self):
        """Test CE backward gradient value for softmax output."""
        from losses import CrossEntropyLoss

        ce = CrossEntropyLoss()
        y_true = np.array([[1.0, 0.0, 0.0]])
        y_pred = np.array([[0.7, 0.2, 0.1]])

        ce.forward(y_pred, y_true)
        grad = ce.backward()

        # For CE with softmax: grad = y_pred - y_true (simplified)
        expected = y_pred - y_true
        np.testing.assert_array_almost_equal(grad, expected)


class TestSoftmaxCrossEntropyLoss:
    """Tests for combined Softmax + CrossEntropy loss (more numerically stable)."""

    def test_softmax_ce_forward(self):
        """Test Softmax+CE forward pass."""
        from losses import SoftmaxCrossEntropyLoss

        loss_fn = SoftmaxCrossEntropyLoss()
        y_true = np.array([[1.0, 0.0, 0.0]])
        logits = np.array([[2.0, 1.0, 0.1]])  # Raw logits, not softmax output

        loss = loss_fn.forward(logits, y_true)

        assert loss > 0
        assert not np.isnan(loss)

    def test_softmax_ce_perfect_logits(self):
        """Test Softmax+CE with strongly correct logits."""
        from losses import SoftmaxCrossEntropyLoss

        loss_fn = SoftmaxCrossEntropyLoss()
        y_true = np.array([[1.0, 0.0, 0.0]])
        logits = np.array([[10.0, 0.0, 0.0]])  # Strong prediction for class 0

        loss = loss_fn.forward(logits, y_true)

        assert loss < 0.1

    def test_softmax_ce_backward(self):
        """Test Softmax+CE backward pass."""
        from losses import SoftmaxCrossEntropyLoss

        loss_fn = SoftmaxCrossEntropyLoss()
        y_true = np.array([[1.0, 0.0, 0.0]])
        logits = np.array([[2.0, 1.0, 0.1]])

        loss_fn.forward(logits, y_true)
        grad = loss_fn.backward()

        assert grad.shape == logits.shape
        # Gradient should be softmax(logits) - y_true

    def test_softmax_ce_numerical_stability(self):
        """Test Softmax+CE is stable with large logits."""
        from losses import SoftmaxCrossEntropyLoss

        loss_fn = SoftmaxCrossEntropyLoss()
        y_true = np.array([[1.0, 0.0, 0.0]])
        logits = np.array([[1000.0, 0.0, 0.0]])  # Very large logit

        loss = loss_fn.forward(logits, y_true)

        assert not np.isnan(loss)
        assert not np.isinf(loss)
        assert loss < 0.01  # Should be very small (correct prediction)


class TestSparseCrossEntropyLoss:
    """Tests for Sparse Cross Entropy (integer labels instead of one-hot)."""

    def test_sparse_ce_forward(self):
        """Test Sparse CE forward pass."""
        from losses import SparseCrossEntropyLoss

        loss_fn = SparseCrossEntropyLoss()
        y_true = np.array([0])  # Class index
        y_pred = np.array([[0.9, 0.05, 0.05]])  # Probabilities

        loss = loss_fn.forward(y_pred, y_true)

        assert loss > 0

    def test_sparse_ce_batch(self):
        """Test Sparse CE with batch."""
        from losses import SparseCrossEntropyLoss

        loss_fn = SparseCrossEntropyLoss()
        y_true = np.array([0, 1, 2])  # Class indices
        y_pred = np.array([
            [0.9, 0.05, 0.05],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8]
        ])

        loss = loss_fn.forward(y_pred, y_true)

        assert loss > 0

    def test_sparse_ce_backward_shape(self):
        """Test Sparse CE backward shape."""
        from losses import SparseCrossEntropyLoss

        loss_fn = SparseCrossEntropyLoss()
        y_true = np.array([0, 1])
        y_pred = np.array([
            [0.9, 0.1],
            [0.2, 0.8]
        ])

        loss_fn.forward(y_pred, y_true)
        grad = loss_fn.backward()

        assert grad.shape == y_pred.shape


class TestLossFactory:
    """Tests for loss function factory."""

    def test_get_loss_mse(self):
        """Test getting MSE loss by name."""
        from losses import get_loss

        loss = get_loss('mse')
        assert loss is not None

    def test_get_loss_ce(self):
        """Test getting Cross Entropy loss by name."""
        from losses import get_loss

        loss = get_loss('cross_entropy')
        assert loss is not None

    def test_get_loss_bce(self):
        """Test getting Binary Cross Entropy loss by name."""
        from losses import get_loss

        loss = get_loss('binary_cross_entropy')
        assert loss is not None

    def test_get_available_losses(self):
        """Test getting list of available losses."""
        from losses import get_available_losses

        losses = get_available_losses()

        assert 'mse' in losses
        assert 'cross_entropy' in losses
