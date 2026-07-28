"""
utils.py — Utility Functions
============================

Helper functions for:
  - Model saving / loading (NumPy .npz files)
  - Time formatting
  - Numeric formatting
  - Miscellaneous helpers

All functions are pure Python / NumPy — no ML frameworks.
"""

import os
import time
import numpy as np
from typing import Dict, List, Optional, Tuple


# ──────────────────────────────────────────────
# Model Persistence
# ──────────────────────────────────────────────

def save_model(filepath: str,
               weights: List[np.ndarray],
               biases: List[np.ndarray],
               architecture: List[int],
               metadata: Optional[Dict] = None) -> None:
    """
    Save the best evolved neural network to a .npz file.

    Parameters
    ----------
    filepath : str
        Path to the output file (e.g. 'weights_ga.npz').
    weights : list of np.ndarray
        Weight matrices for each layer.
    biases : list of np.ndarray
        Bias vectors for each layer.
    architecture : list of int
        Layer sizes, e.g. [784, 128, 64, 10].
    metadata : dict, optional
        Extra info to store (generation, fitness, accuracy, etc.).
    """
    save_dict = {
        'architecture': np.array(architecture),
        'num_layers': np.array(len(weights)),
    }

    # Store each weight matrix and bias vector with indexed keys
    for i, (w, b) in enumerate(zip(weights, biases)):
        save_dict[f'weight_{i}'] = w
        save_dict[f'bias_{i}'] = b

    # Store optional metadata
    if metadata:
        for key, value in metadata.items():
            save_dict[f'meta_{key}'] = np.array(value)

    # np.savez auto-appends '.npz', so strip it to avoid double extension
    if filepath.endswith('.npz'):
        filepath_base = filepath[:-4]
    else:
        filepath_base = filepath
    np.savez(filepath_base, **save_dict)
    print(f"[OK] Model saved to {filepath_base}.npz")


def load_model(filepath: str) -> Tuple[List[np.ndarray], List[np.ndarray], List[int], Dict]:
    """
    Load a saved neural network from a .npz file.

    Returns
    -------
    weights : list of np.ndarray
    biases : list of np.ndarray
    architecture : list of int
    metadata : dict
    """
    # Handle both with and without .npz extension
    if not os.path.exists(filepath):
        if not filepath.endswith('.npz') and os.path.exists(filepath + '.npz'):
            filepath = filepath + '.npz'
        else:
            raise FileNotFoundError(f"Model file not found: {filepath}")

    data = np.load(filepath, allow_pickle=True)

    architecture = data['architecture'].tolist()
    num_layers = int(data['num_layers'])

    weights = [data[f'weight_{i}'] for i in range(num_layers)]
    biases = [data[f'bias_{i}'] for i in range(num_layers)]

    # Extract metadata
    metadata = {}
    for key in data.files:
        if key.startswith('meta_'):
            meta_key = key[5:]  # Strip 'meta_' prefix
            val = data[key]
            # Convert 0-d arrays back to scalars
            metadata[meta_key] = val.item() if val.ndim == 0 else val.tolist()

    print(f"[OK] Model loaded from {filepath}")
    print(f"    Architecture: {' -> '.join(map(str, architecture))}")
    return weights, biases, architecture, metadata


def model_exists(filepath: str) -> bool:
    """Check whether a saved model file exists."""
    return os.path.isfile(filepath)


# ──────────────────────────────────────────────
# Time Formatting
# ──────────────────────────────────────────────

def format_time(seconds: float) -> str:
    """
    Convert seconds into a human-readable string.

    Examples
    --------
    >>> format_time(3661.5)
    '1h 01m 01s'
    >>> format_time(45.2)
    '45s'
    """
    if seconds < 0:
        return "N/A"
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)

    if hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    elif minutes > 0:
        return f"{minutes}m {secs:02d}s"
    else:
        return f"{secs}s"


def estimate_remaining_time(elapsed: float,
                            current_gen: int,
                            total_gens: int) -> str:
    """
    Estimate remaining training time based on average time per generation.

    Uses simple linear extrapolation:
        remaining = (elapsed / current_gen) * (total_gens - current_gen)
    """
    if current_gen <= 0:
        return "Calculating..."
    avg_per_gen = elapsed / current_gen
    remaining = avg_per_gen * (total_gens - current_gen)
    return format_time(remaining)


# ──────────────────────────────────────────────
# Numeric Formatting
# ──────────────────────────────────────────────

def format_percentage(value: float, decimals: int = 2) -> str:
    """Format a 0–1 float as a percentage string."""
    return f"{value * 100:.{decimals}f}%"


def format_number(value: float, decimals: int = 4) -> str:
    """Format a float to a fixed number of decimal places."""
    return f"{value:.{decimals}f}"


# ──────────────────────────────────────────────
# Timer Context Manager
# ──────────────────────────────────────────────

class Timer:
    """
    Simple context manager for timing code blocks.

    Usage
    -----
    >>> with Timer("Training"):
    ...     train()
    [Training] completed in 12m 34s
    """

    def __init__(self, label: str = "Operation"):
        self.label = label
        self.start_time = None
        self.elapsed = 0.0

    def __enter__(self):
        self.start_time = time.time()
        return self

    def __exit__(self, *args):
        self.elapsed = time.time() - self.start_time
        print(f"[{self.label}] completed in {format_time(self.elapsed)}")

    @property
    def current_elapsed(self) -> float:
        """Get elapsed time while still inside the context."""
        if self.start_time is None:
            return 0.0
        return time.time() - self.start_time


# ──────────────────────────────────────────────
# Miscellaneous
# ──────────────────────────────────────────────

def set_random_seed(seed: int = 42) -> None:
    """Set NumPy random seed for reproducibility."""
    np.random.seed(seed)
    print(f"[OK] Random seed set to {seed}")


def count_parameters(architecture: List[int]) -> int:
    """
    Count the total number of trainable parameters in the network.

    For a fully-connected network, each layer has:
        weights: in_size × out_size
        biases:  out_size

    Example
    -------
    >>> count_parameters([784, 128, 64, 10])
    109386
    """
    total = 0
    for i in range(len(architecture) - 1):
        in_size = architecture[i]
        out_size = architecture[i + 1]
        total += in_size * out_size  # weights
        total += out_size            # biases
    return total


def get_default_model_path() -> str:
    """Return the default path for the saved model file."""
    # Save in the same directory as this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(script_dir, "weights_ga.npz")
