"""
dataset.py — MNIST Dataset Loading & Preprocessing
====================================================

Loads the MNIST handwritten digit dataset and prepares it for training.

Data Source:
    - Primary:   tensorflow.keras.datasets.mnist (download only)
    - Fallback:  sklearn.datasets.fetch_openml("mnist_784")

    NO framework is used for training — only for data loading.

Preprocessing Steps:
    1. Load raw MNIST data (60k train + 10k test images)
    2. Normalize pixel values:  [0, 255] → [0, 1]
    3. Flatten images:          28×28 → 784
    4. One-hot encode labels:   5 → [0,0,0,0,0,1,0,0,0,0]

Mathematics of One-Hot Encoding:
    For label y ∈ {0, 1, ..., 9}:
        one_hot[i] = 1 if i == y, else 0

    This converts discrete class labels into a probability-like
    vector format that matches the softmax output for loss computation.
"""

import numpy as np
from typing import Tuple


def one_hot_encode(labels: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """
    Convert integer labels to one-hot encoded vectors.

    Parameters
    ----------
    labels : np.ndarray, shape (N,)
        Integer class labels.
    num_classes : int
        Number of classes (10 for digits).

    Returns
    -------
    np.ndarray, shape (N, num_classes)
        One-hot encoded matrix.

    Example
    -------
    >>> one_hot_encode(np.array([3, 0, 7]), num_classes=10)
    array([[0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
           [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
           [0, 0, 0, 0, 0, 0, 0, 1, 0, 0]])
    """
    n = labels.shape[0]
    one_hot = np.zeros((n, num_classes), dtype=np.float32)
    one_hot[np.arange(n), labels.astype(int)] = 1.0
    return one_hot


def load_mnist() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
                           np.ndarray, np.ndarray]:
    """
    Load and preprocess the MNIST dataset.

    Tries tensorflow.keras first, falls back to sklearn.

    Returns
    -------
    X_train : np.ndarray, shape (60000, 784)
        Training images, normalized to [0, 1].
    y_train : np.ndarray, shape (60000,)
        Training labels (integer).
    y_train_onehot : np.ndarray, shape (60000, 10)
        One-hot encoded training labels.
    X_test : np.ndarray, shape (10000, 784)
        Test images, normalized to [0, 1].
    y_test : np.ndarray, shape (10000,)
        Test labels (integer).
    y_test_onehot : np.ndarray, shape (10000, 10)
        One-hot encoded test labels.
    """
    X_train, y_train, X_test, y_test = _load_raw_mnist()

    # ── Step 1: Normalize pixel values to [0, 1] ──
    # Original pixels are uint8 in range [0, 255].
    # Dividing by 255.0 maps them to [0.0, 1.0].
    # This normalization helps the neural network because:
    #   - Prevents large weight values
    #   - Makes all features comparable in scale
    X_train = X_train.astype(np.float32) / 255.0
    X_test = X_test.astype(np.float32) / 255.0

    # ── Step 2: Flatten 28×28 images to 784-element vectors ──
    # Our neural network expects 1D input vectors.
    X_train = X_train.reshape(-1, 784)
    X_test = X_test.reshape(-1, 784)

    # ── Step 3: One-hot encode labels ──
    y_train_onehot = one_hot_encode(y_train)
    y_test_onehot = one_hot_encode(y_test)

    print(f"[OK] MNIST loaded successfully")
    print(f"    Training:  {X_train.shape[0]:,} samples")
    print(f"    Testing:   {X_test.shape[0]:,} samples")
    print(f"    Input dim: {X_train.shape[1]}")
    print(f"    Classes:   10 (digits 0-9)")

    return X_train, y_train, y_train_onehot, X_test, y_test, y_test_onehot


def _load_raw_mnist():
    """
    Attempt to load raw MNIST data from available sources.

    Priority:
        1. tensorflow.keras.datasets.mnist
        2. sklearn.datasets.fetch_openml
    """
    # ── Try TensorFlow/Keras ──
    try:
        from tensorflow.keras.datasets import mnist
        (X_train, y_train), (X_test, y_test) = mnist.load_data()
        print("[i] MNIST loaded via tensorflow.keras")
        return X_train, y_train, X_test, y_test
    except ImportError:
        print("[i] tensorflow not available, trying sklearn...")

    # ── Try scikit-learn ──
    try:
        from sklearn.datasets import fetch_openml
        mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
        X = mnist.data.astype(np.float32)
        y = mnist.target.astype(np.int64)

        # Standard MNIST split: first 60k train, last 10k test
        X_train, X_test = X[:60000], X[60000:]
        y_train, y_test = y[:60000], y[60000:]

        # sklearn returns already flattened data (784,)
        # but we reshape to (N, 28, 28) for consistency with tf path,
        # then it gets re-flattened in load_mnist()
        X_train = X_train.reshape(-1, 28, 28)
        X_test = X_test.reshape(-1, 28, 28)

        print("[i] MNIST loaded via sklearn")
        return X_train, y_train, X_test, y_test
    except ImportError:
        pass

    raise RuntimeError(
        "Cannot load MNIST dataset.\n"
        "Please install either:\n"
        "  pip install tensorflow\n"
        "  pip install scikit-learn\n"
    )


def get_random_batch(X: np.ndarray,
                     y_onehot: np.ndarray,
                     batch_size: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sample a random mini-batch from the dataset.

    Using mini-batches for GA fitness evaluation is a key performance
    optimization. Evaluating on all 60,000 training samples per individual
    per generation would be extremely slow.

    By evaluating on a random subset (e.g., 1000 samples), we get a
    noisy but unbiased estimate of the true fitness, and training
    becomes orders of magnitude faster.

    Parameters
    ----------
    X : np.ndarray, shape (N, 784)
    y_onehot : np.ndarray, shape (N, 10)
    batch_size : int
        Number of samples to draw (with replacement if batch_size > N).

    Returns
    -------
    X_batch : np.ndarray, shape (batch_size, 784)
    y_batch : np.ndarray, shape (batch_size, 10)
    """
    n = X.shape[0]
    indices = np.random.choice(n, size=min(batch_size, n), replace=False)
    return X[indices], y_onehot[indices]
