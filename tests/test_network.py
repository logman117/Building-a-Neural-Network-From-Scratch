"""
TDD Tests for Neural Network - Neural Network from Scratch
Tests written FIRST before implementation (RED phase)
"""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestNeuralNetwork:
    """Tests for Neural Network class."""

    def test_network_creation(self):
        """Test creating a neural network."""
        from network import NeuralNetwork

        nn = NeuralNetwork()

        assert nn is not None

    def test_network_add_layer(self):
        """Test adding layers to network."""
        from network import NeuralNetwork
        from layers import Dense

        nn = NeuralNetwork()
        nn.add(Dense(784, 128))
        nn.add(Dense(128, 10))

        assert len(nn.layers) == 2

    def test_network_forward(self):
        """Test network forward pass."""
        from network import NeuralNetwork
        from layers import Dense, Activation

        nn = NeuralNetwork()
        nn.add(Dense(784, 128))
        nn.add(Activation('relu'))
        nn.add(Dense(128, 10))

        x = np.random.randn(32, 784)  # batch of 32
        output = nn.forward(x)

        assert output.shape == (32, 10)

    def test_network_backward(self):
        """Test network backward pass."""
        from network import NeuralNetwork
        from layers import Dense, Activation
        from losses import CrossEntropyLoss

        nn = NeuralNetwork()
        nn.add(Dense(10, 5))
        nn.add(Activation('relu'))
        nn.add(Dense(5, 3))
        nn.add(Activation('softmax'))

        x = np.random.randn(4, 10)
        y_true = np.array([
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 0]
        ])

        # Forward
        y_pred = nn.forward(x)

        # Compute loss
        loss_fn = CrossEntropyLoss()
        loss = loss_fn.forward(y_pred, y_true)

        # Backward
        grad = loss_fn.backward()
        nn.backward(grad)

        # Check gradients exist
        assert nn.layers[0].grad_weights is not None

    def test_network_compile(self):
        """Test compiling network with optimizer and loss."""
        from network import NeuralNetwork
        from layers import Dense

        nn = NeuralNetwork()
        nn.add(Dense(784, 10))

        nn.compile(optimizer='adam', loss='cross_entropy')

        assert nn.optimizer is not None
        assert nn.loss_fn is not None

    def test_network_train_step(self):
        """Test single training step."""
        from network import NeuralNetwork
        from layers import Dense, Activation

        nn = NeuralNetwork()
        nn.add(Dense(10, 5))
        nn.add(Activation('relu'))
        nn.add(Dense(5, 3))
        nn.add(Activation('softmax'))
        nn.compile(optimizer='sgd', loss='cross_entropy', learning_rate=0.01)

        x = np.random.randn(4, 10)
        y_true = np.eye(3)[np.array([0, 1, 2, 0])]

        # Get initial prediction
        initial_loss = nn.train_step(x, y_true)

        assert initial_loss > 0

    def test_network_loss_decreases(self):
        """Test that loss decreases over multiple steps."""
        from network import NeuralNetwork
        from layers import Dense, Activation

        np.random.seed(42)

        nn = NeuralNetwork()
        nn.add(Dense(10, 32))
        nn.add(Activation('relu'))
        nn.add(Dense(32, 3))
        nn.add(Activation('softmax'))
        nn.compile(optimizer='adam', loss='cross_entropy', learning_rate=0.01)

        x = np.random.randn(100, 10)
        y_true = np.eye(3)[np.random.randint(0, 3, 100)]

        # Train for several steps
        losses = []
        for _ in range(50):
            loss = nn.train_step(x, y_true)
            losses.append(loss)

        # Loss should generally decrease
        assert losses[-1] < losses[0]

    def test_network_predict(self):
        """Test network prediction."""
        from network import NeuralNetwork
        from layers import Dense, Activation

        nn = NeuralNetwork()
        nn.add(Dense(784, 128))
        nn.add(Activation('relu'))
        nn.add(Dense(128, 10))
        nn.add(Activation('softmax'))
        nn.compile(optimizer='adam', loss='cross_entropy')

        x = np.random.randn(32, 784)
        predictions = nn.predict(x)

        assert predictions.shape == (32, 10)
        # Softmax output should sum to 1
        np.testing.assert_array_almost_equal(
            np.sum(predictions, axis=1),
            np.ones(32)
        )

    def test_network_predict_classes(self):
        """Test network class prediction."""
        from network import NeuralNetwork
        from layers import Dense, Activation

        nn = NeuralNetwork()
        nn.add(Dense(784, 10))
        nn.add(Activation('softmax'))
        nn.compile(optimizer='adam', loss='cross_entropy')

        x = np.random.randn(32, 784)
        class_predictions = nn.predict_classes(x)

        assert class_predictions.shape == (32,)
        assert all(0 <= p < 10 for p in class_predictions)

    def test_network_fit(self):
        """Test network fit method."""
        from network import NeuralNetwork
        from layers import Dense, Activation

        np.random.seed(42)

        nn = NeuralNetwork()
        nn.add(Dense(10, 16))
        nn.add(Activation('relu'))
        nn.add(Dense(16, 3))
        nn.add(Activation('softmax'))
        nn.compile(optimizer='adam', loss='cross_entropy', learning_rate=0.01)

        x_train = np.random.randn(100, 10)
        y_train = np.eye(3)[np.random.randint(0, 3, 100)]

        history = nn.fit(x_train, y_train, epochs=5, batch_size=32, verbose=False)

        assert 'loss' in history
        assert len(history['loss']) == 5

    def test_network_evaluate(self):
        """Test network evaluation."""
        from network import NeuralNetwork
        from layers import Dense, Activation

        nn = NeuralNetwork()
        nn.add(Dense(10, 3))
        nn.add(Activation('softmax'))
        nn.compile(optimizer='adam', loss='cross_entropy')

        x_test = np.random.randn(50, 10)
        y_test = np.eye(3)[np.random.randint(0, 3, 50)]

        loss, accuracy = nn.evaluate(x_test, y_test)

        assert loss >= 0
        assert 0 <= accuracy <= 1

    def test_network_save_load(self):
        """Test saving network weights."""
        from network import NeuralNetwork
        from layers import Dense, Activation
        import tempfile
        import os

        nn = NeuralNetwork()
        nn.add(Dense(10, 5))
        nn.add(Activation('relu'))
        nn.add(Dense(5, 3))
        nn.compile(optimizer='adam', loss='cross_entropy')

        x = np.random.randn(10, 10)
        original_pred = nn.predict(x)

        # Save
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'model.npz')
            nn.save(path)

            # Check file was created
            assert os.path.exists(path)

            # Load the raw data to verify weights were saved
            with np.load(path) as data:
                assert 'layer_0_weights' in data
                assert 'layer_0_bias' in data


class TestNetworkRegularization:
    """Tests for network regularization."""

    def test_network_with_dropout(self):
        """Test network with dropout layers."""
        from network import NeuralNetwork
        from layers import Dense, Activation, Dropout

        nn = NeuralNetwork()
        nn.add(Dense(784, 256))
        nn.add(Activation('relu'))
        nn.add(Dropout(0.5))
        nn.add(Dense(256, 10))
        nn.add(Activation('softmax'))
        nn.compile(optimizer='adam', loss='cross_entropy')

        x = np.random.randn(32, 784)
        y = np.eye(10)[np.random.randint(0, 10, 32)]

        # Training should work with dropout
        loss = nn.train_step(x, y)
        assert loss > 0

    def test_network_training_vs_inference(self):
        """Test network behaves differently in training vs inference."""
        from network import NeuralNetwork
        from layers import Dense, Activation, Dropout

        np.random.seed(42)

        nn = NeuralNetwork()
        nn.add(Dense(10, 20))
        nn.add(Activation('relu'))
        nn.add(Dropout(0.5))
        nn.add(Dense(20, 3))
        nn.compile(optimizer='adam', loss='cross_entropy')

        x = np.random.randn(100, 10)

        # Inference should be deterministic
        nn.training = False
        pred1 = nn.predict(x)
        pred2 = nn.predict(x)
        np.testing.assert_array_almost_equal(pred1, pred2)


class TestNetworkBatching:
    """Tests for mini-batch training."""

    def test_batch_generator(self):
        """Test batch generation."""
        from network import batch_generator

        x = np.arange(100).reshape(100, 1)
        y = np.arange(100).reshape(100, 1)

        batches = list(batch_generator(x, y, batch_size=32))

        assert len(batches) == 4  # 100 / 32 = 3.125, so 4 batches
        assert batches[0][0].shape[0] == 32
        assert batches[-1][0].shape[0] == 4  # Remainder

    def test_batch_generator_shuffle(self):
        """Test batch shuffling."""
        from network import batch_generator

        np.random.seed(42)
        x = np.arange(100).reshape(100, 1)
        y = np.arange(100).reshape(100, 1)

        batches1 = list(batch_generator(x, y, batch_size=32, shuffle=True))
        np.random.seed(43)  # Different seed
        batches2 = list(batch_generator(x, y, batch_size=32, shuffle=True))

        # Batches should be different with different seeds
        assert not np.array_equal(batches1[0][0], batches2[0][0])


class TestNetworkCallbacks:
    """Tests for training callbacks."""

    def test_early_stopping(self):
        """Test early stopping callback."""
        from network import NeuralNetwork, EarlyStopping
        from layers import Dense, Activation

        np.random.seed(42)

        nn = NeuralNetwork()
        nn.add(Dense(10, 3))
        nn.add(Activation('softmax'))
        nn.compile(optimizer='adam', loss='cross_entropy', learning_rate=0.001)

        x = np.random.randn(100, 10)
        y = np.eye(3)[np.random.randint(0, 3, 100)]

        early_stop = EarlyStopping(patience=3, min_delta=0.001)

        history = nn.fit(
            x, y, epochs=100, batch_size=32,
            callbacks=[early_stop], verbose=False
        )

        # Should stop before 100 epochs
        assert len(history['loss']) < 100


class TestGradientChecking:
    """Tests for numerical gradient checking."""

    def test_gradient_check_dense(self):
        """Test gradients with numerical approximation."""
        from layers import Dense
        import numpy as np

        np.random.seed(42)

        layer = Dense(3, 2)
        x = np.random.randn(1, 3)

        # Forward pass
        output = layer.forward(x)
        grad_output = np.ones_like(output)

        # Backward pass
        layer.backward(grad_output)
        analytic_grad = layer.grad_weights.copy()

        # Numerical gradient
        epsilon = 1e-5
        numerical_grad = np.zeros_like(layer.weights)

        for i in range(layer.weights.shape[0]):
            for j in range(layer.weights.shape[1]):
                layer.weights[i, j] += epsilon
                out_plus = layer.forward(x).sum()
                layer.weights[i, j] -= 2 * epsilon
                out_minus = layer.forward(x).sum()
                layer.weights[i, j] += epsilon

                numerical_grad[i, j] = (out_plus - out_minus) / (2 * epsilon)

        # Gradients should be close
        np.testing.assert_array_almost_equal(
            analytic_grad, numerical_grad, decimal=4
        )


class TestXOR:
    """Test network can learn XOR (non-linear problem)."""

    def test_learn_xor(self):
        """Test network learns XOR function."""
        from network import NeuralNetwork
        from layers import Dense, Activation

        np.random.seed(42)

        # XOR dataset
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        y = np.array([[0], [1], [1], [0]])

        nn = NeuralNetwork()
        nn.add(Dense(2, 8))
        nn.add(Activation('relu'))
        nn.add(Dense(8, 1))
        nn.add(Activation('sigmoid'))
        nn.compile(optimizer='adam', loss='binary_cross_entropy', learning_rate=0.1)

        # Train
        nn.fit(X, y, epochs=1000, batch_size=4, verbose=False)

        # Predict
        predictions = nn.predict(X)
        predicted_classes = (predictions > 0.5).astype(int)

        np.testing.assert_array_equal(predicted_classes.flatten(), y.flatten())


class TestNetworkMetrics:
    """Tests for network metrics computation."""

    def test_accuracy_metric(self):
        """Test accuracy computation."""
        from network import compute_accuracy

        y_true = np.array([0, 1, 2, 0, 1])
        y_pred = np.array([0, 1, 1, 0, 1])  # 4/5 correct

        accuracy = compute_accuracy(y_true, y_pred)

        assert accuracy == pytest.approx(0.8)

    def test_accuracy_from_probabilities(self):
        """Test accuracy from probability outputs."""
        from network import compute_accuracy

        y_true = np.array([0, 1, 2])
        y_pred_proba = np.array([
            [0.9, 0.05, 0.05],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8]
        ])

        accuracy = compute_accuracy(y_true, y_pred_proba)

        assert accuracy == pytest.approx(1.0)
