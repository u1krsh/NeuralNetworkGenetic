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


def get_class_mapping() -> dict:
    """
    Returns the mapping from class index to character for EMNIST Balanced.
    47 classes: 0-9 (digits), A-Z (uppercase), a,b,d,e,f,g,h,n,q,r,t (lowercase).
    """
    chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"
    return {i: chars[i] for i in range(len(chars))}


def load_emnist() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
                           np.ndarray, np.ndarray]:
    """
    Load and preprocess the EMNIST Balanced dataset.

    Returns
    -------
    X_train : np.ndarray, shape (112800, 784)
    y_train : np.ndarray, shape (112800,)
    y_train_onehot : np.ndarray, shape (112800, 47)
    X_test : np.ndarray, shape (18800, 784)
    y_test : np.ndarray, shape (18800,)
    y_test_onehot : np.ndarray, shape (18800, 47)
    """
    X_train, y_train, X_test, y_test = _load_raw_emnist()

    # ── Step 1: Normalize pixel values to [0, 1] ──
    X_train = X_train.astype(np.float32) / 255.0
    X_test = X_test.astype(np.float32) / 255.0

    # ── Step 2: Flatten 28×28 images to 784-element vectors ──
    X_train = X_train.reshape(-1, 784)
    X_test = X_test.reshape(-1, 784)

    # ── Step 3: One-hot encode labels (47 classes) ──
    y_train_onehot = one_hot_encode(y_train, num_classes=47)
    y_test_onehot = one_hot_encode(y_test, num_classes=47)

    print(f"[OK] EMNIST Balanced loaded successfully")
    print(f"    Training:  {X_train.shape[0]:,} samples")
    print(f"    Testing:   {X_test.shape[0]:,} samples")
    print(f"    Input dim: {X_train.shape[1]}")
    print(f"    Classes:   47 (digits + letters)")

    return X_train, y_train, y_train_onehot, X_test, y_test, y_test_onehot


def _load_raw_emnist():
    """
    Attempt to load raw EMNIST data from openml.
    """
    # ── Try scikit-learn ──
    try:
        from sklearn.datasets import fetch_openml
        print("[i] Fetching EMNIST Balanced from OpenML (this may take a minute on first run)...")
        # EMNIST Balanced (47 classes) from OpenML
        emnist = fetch_openml('emnist_balanced', version=1, as_frame=False, parser='auto')
        
        # EMNIST from OpenML is often transposed compared to MNIST.
        # It needs to be reshaped, transposed, and flattened back.
        X = emnist.data.astype(np.float32)
        X = X.reshape(-1, 28, 28)
        X = np.transpose(X, (0, 2, 1)) # Transpose each image to fix rotation
        X = X.reshape(-1, 784)
        
        y = emnist.target.astype(np.int64)

        # Standard EMNIST Balanced split: 112,800 train, 18,800 test
        X_train, X_test = X[:112800], X[112800:]
        y_train, y_test = y[:112800], y[112800:]

        X_train = X_train.reshape(-1, 28, 28)
        X_test = X_test.reshape(-1, 28, 28)

        print("[i] EMNIST loaded via sklearn")
        return X_train, y_train, X_test, y_test
    except ImportError:
        pass

    raise RuntimeError(
        "Cannot load EMNIST dataset.\n"
        "Please install scikit-learn:\n"
        "  pip install scikit-learn\n"
    )


def get_random_batch(X: np.ndarray,
                     y_onehot: np.ndarray,
                     batch_size: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sample a random mini-batch from the dataset.

    Parameters
    ----------
    X : np.ndarray, shape (N, 784)
    y_onehot : np.ndarray, shape (N, 47)
    batch_size : int
        Number of samples to draw (with replacement if batch_size > N).

    Returns
    -------
    X_batch : np.ndarray, shape (batch_size, 784)
    y_batch : np.ndarray, shape (batch_size, 47)
    """
    n = X.shape[0]
    indices = np.random.choice(n, size=min(batch_size, n), replace=False)
    return X[indices], y_onehot[indices]
