"""
TDD Tests for Optimizers - Neural Network from Scratch
Tests written FIRST before implementation (RED phase)
"""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestSGD:
    """Tests for Stochastic Gradient Descent optimizer."""

    def test_sgd_creation(self):
        """Test creating SGD optimizer."""
        from optimizers import SGD

        optimizer = SGD(learning_rate=0.01)

        assert optimizer is not None
        assert optimizer.learning_rate == 0.01

    def test_sgd_step(self):
        """Test SGD update step."""
        from optimizers import SGD

        optimizer = SGD(learning_rate=0.1)

        # Simulate a parameter and gradient
        param = np.array([[1.0, 2.0]])
        grad = np.array([[0.1, 0.2]])

        new_param = optimizer.step([param], [grad])[0]

        # param = param - lr * grad = [1, 2] - 0.1 * [0.1, 0.2] = [0.99, 1.98]
        expected = np.array([[0.99, 1.98]])
        np.testing.assert_array_almost_equal(new_param, expected)

    def test_sgd_multiple_params(self):
        """Test SGD with multiple parameters."""
        from optimizers import SGD

        optimizer = SGD(learning_rate=0.1)

        params = [np.array([[1.0]]), np.array([[2.0]])]
        grads = [np.array([[1.0]]), np.array([[1.0]])]

        new_params = optimizer.step(params, grads)

        assert len(new_params) == 2
        assert new_params[0][0, 0] == pytest.approx(0.9, rel=1e-6)
        assert new_params[1][0, 0] == pytest.approx(1.9, rel=1e-6)

    def test_sgd_weight_decay(self):
        """Test SGD with L2 weight decay."""
        from optimizers import SGD

        optimizer = SGD(learning_rate=0.1, weight_decay=0.01)

        param = np.array([[10.0]])
        grad = np.array([[0.0]])  # Zero gradient to isolate weight decay

        new_param = optimizer.step([param], [grad])[0]

        # With weight decay: param = param - lr * (grad + wd * param)
        # = 10 - 0.1 * (0 + 0.01 * 10) = 10 - 0.01 = 9.99
        expected = 10.0 - 0.1 * 0.01 * 10.0
        assert new_param[0, 0] == pytest.approx(expected, rel=1e-6)


class TestSGDMomentum:
    """Tests for SGD with Momentum optimizer."""

    def test_momentum_creation(self):
        """Test creating Momentum optimizer."""
        from optimizers import SGDMomentum

        optimizer = SGDMomentum(learning_rate=0.01, momentum=0.9)

        assert optimizer is not None
        assert optimizer.learning_rate == 0.01
        assert optimizer.momentum == 0.9

    def test_momentum_first_step(self):
        """Test Momentum first step (no velocity)."""
        from optimizers import SGDMomentum

        optimizer = SGDMomentum(learning_rate=0.1, momentum=0.9)

        param = np.array([[1.0]])
        grad = np.array([[1.0]])

        # Initialize optimizer for this param
        optimizer.initialize([param])
        new_param = optimizer.step([param], [grad])[0]

        # First step: v = momentum * 0 + grad = 1.0
        # param = param - lr * v = 1 - 0.1 * 1 = 0.9
        assert new_param[0, 0] == pytest.approx(0.9, rel=1e-6)

    def test_momentum_accumulates(self):
        """Test Momentum velocity accumulates over steps."""
        from optimizers import SGDMomentum

        optimizer = SGDMomentum(learning_rate=0.1, momentum=0.9)

        param = np.array([[1.0]])
        grad = np.array([[1.0]])

        optimizer.initialize([param])

        # Step 1
        param = optimizer.step([param], [grad])[0]
        # Step 2: velocity should accumulate
        param = optimizer.step([param], [grad])[0]

        # After 2 steps with same gradient, param should have moved more
        # v1 = 1.0, p1 = 1 - 0.1*1 = 0.9
        # v2 = 0.9*1.0 + 1.0 = 1.9, p2 = 0.9 - 0.1*1.9 = 0.71
        assert param[0, 0] == pytest.approx(0.71, rel=1e-6)


class TestRMSprop:
    """Tests for RMSprop optimizer."""

    def test_rmsprop_creation(self):
        """Test creating RMSprop optimizer."""
        from optimizers import RMSprop

        optimizer = RMSprop(learning_rate=0.001, rho=0.9)

        assert optimizer is not None
        assert optimizer.learning_rate == 0.001
        assert optimizer.rho == 0.9

    def test_rmsprop_step(self):
        """Test RMSprop update step."""
        from optimizers import RMSprop

        optimizer = RMSprop(learning_rate=0.1, rho=0.9, epsilon=1e-8)

        param = np.array([[1.0]])
        grad = np.array([[1.0]])

        optimizer.initialize([param])
        new_param = optimizer.step([param], [grad])[0]

        # s = rho * 0 + (1-rho) * grad^2 = 0.1 * 1 = 0.1
        # param = param - lr * grad / sqrt(s + eps)
        s = 0.1
        expected = 1.0 - 0.1 * 1.0 / np.sqrt(s + 1e-8)
        assert new_param[0, 0] == pytest.approx(expected, rel=1e-4)

    def test_rmsprop_adapts_learning_rate(self):
        """Test RMSprop adapts to gradient magnitude."""
        from optimizers import RMSprop

        optimizer = RMSprop(learning_rate=0.1, rho=0.9)

        # Large gradient
        param1 = np.array([[1.0]])
        grad1 = np.array([[10.0]])

        # Small gradient
        param2 = np.array([[1.0]])
        grad2 = np.array([[0.1]])

        optimizer.initialize([param1, param2])
        new_params = optimizer.step([param1, param2], [grad1, grad2])

        # Large gradient should have smaller effective learning rate
        update1 = np.abs(param1[0, 0] - new_params[0][0, 0])
        update2 = np.abs(param2[0, 0] - new_params[1][0, 0])

        # RMSprop normalizes updates, so they should be more similar
        assert update1 / update2 < 10  # Without RMSprop would be 100x


class TestAdam:
    """Tests for Adam optimizer."""

    def test_adam_creation(self):
        """Test creating Adam optimizer."""
        from optimizers import Adam

        optimizer = Adam(learning_rate=0.001, beta1=0.9, beta2=0.999)

        assert optimizer is not None
        assert optimizer.learning_rate == 0.001
        assert optimizer.beta1 == 0.9
        assert optimizer.beta2 == 0.999

    def test_adam_step(self):
        """Test Adam update step."""
        from optimizers import Adam

        optimizer = Adam(learning_rate=0.1, beta1=0.9, beta2=0.999, epsilon=1e-8)

        param = np.array([[1.0]])
        grad = np.array([[1.0]])

        optimizer.initialize([param])
        new_param = optimizer.step([param], [grad])[0]

        # Should have updated
        assert new_param[0, 0] != param[0, 0]

    def test_adam_bias_correction(self):
        """Test Adam applies bias correction."""
        from optimizers import Adam

        optimizer = Adam(learning_rate=0.1, beta1=0.9, beta2=0.999)

        param = np.array([[1.0]])
        grad = np.array([[1.0]])

        optimizer.initialize([param])

        # First step - bias correction is crucial here
        new_param = optimizer.step([param], [grad])[0]

        # Without bias correction, m_hat and v_hat would be much smaller
        # With correction: m_hat = m / (1 - beta1^t), v_hat = v / (1 - beta2^t)
        # This ensures meaningful updates from the first step
        update = np.abs(param[0, 0] - new_param[0, 0])
        assert update > 0.05  # Should be meaningful, not tiny

    def test_adam_converges(self):
        """Test Adam converges to minimum of x^2."""
        from optimizers import Adam

        optimizer = Adam(learning_rate=0.1, beta1=0.9, beta2=0.999)

        param = np.array([[5.0]])  # Start at x=5

        optimizer.initialize([param])

        # Run 100 steps minimizing x^2 (gradient = 2x)
        for _ in range(100):
            grad = 2 * param
            param = optimizer.step([param], [grad])[0]

        # Should converge close to 0
        assert np.abs(param[0, 0]) < 0.1

    def test_adam_weight_decay(self):
        """Test Adam with weight decay (AdamW style)."""
        from optimizers import Adam

        optimizer = Adam(learning_rate=0.1, weight_decay=0.01)

        param = np.array([[10.0]])
        grad = np.array([[0.0]])  # Zero gradient

        optimizer.initialize([param])
        new_param = optimizer.step([param], [grad])[0]

        # Weight decay should still reduce param even with zero gradient
        assert new_param[0, 0] < param[0, 0]


class TestAdagrad:
    """Tests for Adagrad optimizer."""

    def test_adagrad_creation(self):
        """Test creating Adagrad optimizer."""
        from optimizers import Adagrad

        optimizer = Adagrad(learning_rate=0.01)

        assert optimizer is not None
        assert optimizer.learning_rate == 0.01

    def test_adagrad_step(self):
        """Test Adagrad update step."""
        from optimizers import Adagrad

        optimizer = Adagrad(learning_rate=0.1, epsilon=1e-8)

        param = np.array([[1.0]])
        grad = np.array([[1.0]])

        optimizer.initialize([param])
        new_param = optimizer.step([param], [grad])[0]

        # g = grad^2 = 1, param = param - lr * grad / sqrt(g + eps)
        expected = 1.0 - 0.1 * 1.0 / np.sqrt(1.0 + 1e-8)
        assert new_param[0, 0] == pytest.approx(expected, rel=1e-4)

    def test_adagrad_learning_rate_decay(self):
        """Test Adagrad's effective learning rate decays."""
        from optimizers import Adagrad

        optimizer = Adagrad(learning_rate=0.1)

        param = np.array([[1.0]])
        grad = np.array([[1.0]])

        optimizer.initialize([param])

        updates = []
        for _ in range(5):
            old_param = param.copy()
            param = optimizer.step([param], [grad])[0]
            updates.append(np.abs(old_param[0, 0] - param[0, 0]))

        # Each update should be smaller than the previous
        for i in range(len(updates) - 1):
            assert updates[i] > updates[i + 1]


class TestOptimizerFactory:
    """Tests for optimizer factory."""

    def test_get_optimizer_sgd(self):
        """Test getting SGD by name."""
        from optimizers import get_optimizer

        optimizer = get_optimizer('sgd', learning_rate=0.01)
        assert optimizer is not None

    def test_get_optimizer_momentum(self):
        """Test getting Momentum by name."""
        from optimizers import get_optimizer

        optimizer = get_optimizer('momentum', learning_rate=0.01)
        assert optimizer is not None

    def test_get_optimizer_adam(self):
        """Test getting Adam by name."""
        from optimizers import get_optimizer

        optimizer = get_optimizer('adam', learning_rate=0.001)
        assert optimizer is not None

    def test_get_optimizer_rmsprop(self):
        """Test getting RMSprop by name."""
        from optimizers import get_optimizer

        optimizer = get_optimizer('rmsprop', learning_rate=0.001)
        assert optimizer is not None

    def test_get_available_optimizers(self):
        """Test getting list of available optimizers."""
        from optimizers import get_available_optimizers

        optimizers = get_available_optimizers()

        assert 'sgd' in optimizers
        assert 'adam' in optimizers
        assert 'rmsprop' in optimizers


class TestLearningRateScheduler:
    """Tests for learning rate schedulers."""

    def test_step_scheduler(self):
        """Test step learning rate scheduler."""
        from optimizers import StepScheduler

        scheduler = StepScheduler(initial_lr=0.1, step_size=10, gamma=0.1)

        assert scheduler.get_lr(epoch=0) == pytest.approx(0.1)
        assert scheduler.get_lr(epoch=9) == pytest.approx(0.1)
        assert scheduler.get_lr(epoch=10) == pytest.approx(0.01)
        assert scheduler.get_lr(epoch=20) == pytest.approx(0.001)

    def test_exponential_scheduler(self):
        """Test exponential learning rate scheduler."""
        from optimizers import ExponentialScheduler

        scheduler = ExponentialScheduler(initial_lr=0.1, gamma=0.95)

        assert scheduler.get_lr(epoch=0) == pytest.approx(0.1)
        assert scheduler.get_lr(epoch=1) == pytest.approx(0.1 * 0.95)
        assert scheduler.get_lr(epoch=2) == pytest.approx(0.1 * 0.95 ** 2)

    def test_cosine_scheduler(self):
        """Test cosine annealing scheduler."""
        from optimizers import CosineScheduler

        scheduler = CosineScheduler(initial_lr=0.1, T_max=100, eta_min=0.001)

        assert scheduler.get_lr(epoch=0) == pytest.approx(0.1)
        assert scheduler.get_lr(epoch=50) == pytest.approx(0.0505, rel=0.01)
        assert scheduler.get_lr(epoch=100) == pytest.approx(0.001)
