"""
Utilities - Neural Network from Scratch
Data loading and preprocessing utilities.
"""

import numpy as np
import os
import gzip
import urllib.request
from typing import Tuple


def download_file(url: str, filepath: str):
    """Download file from URL if not already present."""
    if not os.path.exists(filepath):
        print(f"Downloading {url}...")
        urllib.request.urlretrieve(url, filepath)
        print(f"Downloaded to {filepath}")


def load_mnist(data_dir: str = './data') -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load MNIST dataset.
    Returns: x_train, y_train, x_test, y_test
    """
    os.makedirs(data_dir, exist_ok=True)

    # MNIST URLs - use ossci-datasets mirror (more reliable)
    base_url = 'https://ossci-datasets.s3.amazonaws.com/mnist/'
    files = {
        'train_images': 'train-images-idx3-ubyte.gz',
        'train_labels': 'train-labels-idx1-ubyte.gz',
        'test_images': 't10k-images-idx3-ubyte.gz',
        'test_labels': 't10k-labels-idx1-ubyte.gz'
    }

    # Download files
    for name, filename in files.items():
        filepath = os.path.join(data_dir, filename)
        download_file(base_url + filename, filepath)

    # Load training images
    with gzip.open(os.path.join(data_dir, files['train_images']), 'rb') as f:
        x_train = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784)

    # Load training labels
    with gzip.open(os.path.join(data_dir, files['train_labels']), 'rb') as f:
        y_train = np.frombuffer(f.read(), np.uint8, offset=8)

    # Load test images
    with gzip.open(os.path.join(data_dir, files['test_images']), 'rb') as f:
        x_test = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784)

    # Load test labels
    with gzip.open(os.path.join(data_dir, files['test_labels']), 'rb') as f:
        y_test = np.frombuffer(f.read(), np.uint8, offset=8)

    return x_train, y_train, x_test, y_test


def load_fashion_mnist(data_dir: str = './data') -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load Fashion-MNIST dataset.
    Returns: x_train, y_train, x_test, y_test
    """
    os.makedirs(data_dir, exist_ok=True)

    # Fashion-MNIST URLs
    base_url = 'http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/'
    files = {
        'train_images': 'train-images-idx3-ubyte.gz',
        'train_labels': 'train-labels-idx1-ubyte.gz',
        'test_images': 't10k-images-idx3-ubyte.gz',
        'test_labels': 't10k-labels-idx1-ubyte.gz'
    }

    # Download files
    for name, filename in files.items():
        filepath = os.path.join(data_dir, 'fashion_' + filename)
        download_file(base_url + filename, filepath)

    # Load training images
    with gzip.open(os.path.join(data_dir, 'fashion_' + files['train_images']), 'rb') as f:
        x_train = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784)

    # Load training labels
    with gzip.open(os.path.join(data_dir, 'fashion_' + files['train_labels']), 'rb') as f:
        y_train = np.frombuffer(f.read(), np.uint8, offset=8)

    # Load test images
    with gzip.open(os.path.join(data_dir, 'fashion_' + files['test_images']), 'rb') as f:
        x_test = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784)

    # Load test labels
    with gzip.open(os.path.join(data_dir, 'fashion_' + files['test_labels']), 'rb') as f:
        y_test = np.frombuffer(f.read(), np.uint8, offset=8)

    return x_train, y_train, x_test, y_test


def preprocess_data(
    x: np.ndarray,
    normalize: bool = True,
    flatten: bool = True
) -> np.ndarray:
    """Preprocess image data."""
    x = x.astype(np.float32)

    if normalize:
        x = x / 255.0

    if flatten and x.ndim > 2:
        x = x.reshape(x.shape[0], -1)

    return x


def one_hot_encode(y: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """Convert integer labels to one-hot encoding."""
    return np.eye(num_classes)[y]


def train_test_split(
    x: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split data into training and test sets."""
    if random_state is not None:
        np.random.seed(random_state)

    n_samples = x.shape[0]
    n_test = int(n_samples * test_size)

    indices = np.random.permutation(n_samples)
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]

    return x[train_indices], x[test_indices], y[train_indices], y[test_indices]


def standardize(x_train: np.ndarray, x_test: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
    """Standardize features (zero mean, unit variance)."""
    mean = np.mean(x_train, axis=0)
    std = np.std(x_train, axis=0) + 1e-8

    x_train_std = (x_train - mean) / std

    if x_test is not None:
        x_test_std = (x_test - mean) / std
        return x_train_std, x_test_std

    return x_train_std, None


def augment_data(x: np.ndarray, y: np.ndarray, augment_factor: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simple data augmentation for images.
    Adds noise and slight rotations.
    """
    augmented_x = [x]
    augmented_y = [y]

    for _ in range(augment_factor - 1):
        # Add Gaussian noise
        noise = np.random.normal(0, 0.1, x.shape)
        noisy_x = np.clip(x + noise, 0, 1)
        augmented_x.append(noisy_x)
        augmented_y.append(y)

    return np.vstack(augmented_x), np.hstack(augmented_y)


def shuffle_data(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Shuffle data."""
    indices = np.random.permutation(len(x))
    return x[indices], y[indices]


# Fashion-MNIST class names
FASHION_MNIST_CLASSES = [
    'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
]

# MNIST class names
MNIST_CLASSES = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']


def get_class_name(label: int, dataset: str = 'mnist') -> str:
    """Get class name for a label."""
    if dataset.lower() == 'mnist':
        return MNIST_CLASSES[label]
    elif dataset.lower() == 'fashion_mnist':
        return FASHION_MNIST_CLASSES[label]
    else:
        return str(label)
