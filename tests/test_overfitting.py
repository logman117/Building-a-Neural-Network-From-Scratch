"""Overfitting prevention tests for neural network from scratch."""
import pytest
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def _make_classification(n_samples=500, n_features=20, n_classes=3, seed=42):
    """Generate a simple linearly-separable classification dataset."""
    rng = np.random.RandomState(seed)
    X = rng.randn(n_samples, n_features).astype(np.float32)
    # Create separable classes using a random projection
    W_true = rng.randn(n_features, n_classes)
    logits = X @ W_true
    y = np.argmax(logits, axis=1)
    return X, y


def _build_and_train(X_train, y_train, seed=42, epochs=30):
    """Build a small network and train it."""
    from network import NeuralNetwork, EarlyStopping
    from layers import Dense, Activation, Dropout
    from utils import one_hot_encode

    np.random.seed(seed)

    n_classes = len(np.unique(y_train))
    y_oh = one_hot_encode(y_train, n_classes)

    nn = NeuralNetwork()
    nn.add(Dense(X_train.shape[1], 64))
    nn.add(Activation('relu'))
    nn.add(Dropout(rate=0.2))
    nn.add(Dense(64, 32))
    nn.add(Activation('relu'))
    nn.add(Dense(32, n_classes))
    nn.add(Activation('softmax'))
    nn.compile(optimizer='adam', loss='cross_entropy', learning_rate=0.01)

    early_stop = EarlyStopping(patience=5, min_delta=0.001)
    history = nn.fit(
        X_train, y_oh, epochs=epochs, batch_size=32,
        callbacks=[early_stop], verbose=False
    )
    return nn, history


class TestOverfitting:
    """Tests to ensure model doesn't overfit."""

    def test_train_test_gap(self):
        """Test that train/test accuracy gap is < 10%."""
        from network import compute_accuracy
        from utils import one_hot_encode

        X, y = _make_classification(n_samples=1000, seed=42)

        # Split 80/20
        split = int(len(X) * 0.8)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        nn, _ = _build_and_train(X_train, y_train, seed=42, epochs=30)

        # Evaluate on train and test
        y_train_oh = one_hot_encode(y_train, len(np.unique(y)))
        y_test_oh = one_hot_encode(y_test, len(np.unique(y)))
        _, train_acc = nn.evaluate(X_train, y_train_oh)
        _, test_acc = nn.evaluate(X_test, y_test_oh)

        gap = train_acc - test_acc
        assert gap < 0.10, (
            f"Overfitting detected: train_acc={train_acc:.3f}, "
            f"test_acc={test_acc:.3f}, gap={gap:.3f}"
        )

    def test_multi_seed_stability(self):
        """Test model stability across random seeds."""
        from network import compute_accuracy
        from utils import one_hot_encode

        X, y = _make_classification(n_samples=400, seed=0)

        # Fixed split so only the model seed varies
        split = int(len(X) * 0.8)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]
        y_test_oh = one_hot_encode(y_test, len(np.unique(y)))

        accuracies = []
        for seed in [42, 123, 456, 789, 2024]:
            nn, _ = _build_and_train(X_train, y_train, seed=seed, epochs=40)
            _, acc = nn.evaluate(X_test, y_test_oh)
            accuracies.append(acc)

        std = np.std(accuracies)
        assert std < 0.05, (
            f"Model unstable across seeds: std={std:.3f}, "
            f"accuracies={[f'{a:.3f}' for a in accuracies]}"
        )

    def test_early_stopping_works(self):
        """Test that early stopping prevents overfitting."""
        from network import NeuralNetwork, EarlyStopping
        from layers import Dense, Activation
        from utils import one_hot_encode

        np.random.seed(42)

        X, y = _make_classification(n_samples=200, seed=42)
        y_oh = one_hot_encode(y, len(np.unique(y)))

        nn = NeuralNetwork()
        nn.add(Dense(20, 32))
        nn.add(Activation('relu'))
        nn.add(Dense(32, 3))
        nn.add(Activation('softmax'))
        nn.compile(optimizer='adam', loss='cross_entropy', learning_rate=0.01)

        max_epochs = 200
        early_stop = EarlyStopping(patience=5, min_delta=0.001)
        history = nn.fit(
            X, y_oh, epochs=max_epochs, batch_size=32,
            callbacks=[early_stop], verbose=False
        )

        # Early stopping should have triggered before max epochs
        assert len(history['loss']) < max_epochs, (
            f"Early stopping did not trigger: ran all {max_epochs} epochs"
        )
