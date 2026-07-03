"""
chromosome.py — Chromosome Encoding / Decoding
================================================

In a Genetic Algorithm, each individual is represented as a "chromosome" —
a 1D vector of genes. For neural network optimization, the genes are the
network's weights and biases.

Encoding (Network → Chromosome):
    [W1.flatten(), b1.flatten(), W2.flatten(), b2.flatten(), ...]
    All weight matrices and bias vectors are concatenated into one flat array.

Decoding (Chromosome → Network):
    The flat array is sliced and reshaped back into the original
    weight matrices and bias vectors using the known architecture.

Example for architecture [784, 128, 64, 10]:
    Layer 1: W1 (784×128) + b1 (128) = 100,480 genes
    Layer 2: W2 (128×64)  + b2 (64)  =   8,256 genes
    Layer 3: W3 (64×10)   + b3 (10)  =     650 genes
    Total: 109,386 genes per chromosome
"""

import numpy as np
from typing import List, Tuple


class Chromosome:
    """
    Represents a single individual in the GA population.

    Each chromosome encodes a complete neural network as a flat gene vector.

    Attributes
    ----------
    genes : np.ndarray
        1D array of all weights and biases (the "DNA").
    architecture : list of int
        Network layer sizes, e.g. [784, 128, 64, 10].
    fitness : float
        Cached fitness value (higher is better).
    accuracy : float
        Cached classification accuracy.
    loss : float
        Cached cross-entropy loss.
    """

    def __init__(self,
                 genes: np.ndarray,
                 architecture: List[int]):
        self.genes = genes.astype(np.float32)
        self.architecture = architecture
        self.fitness = -np.inf   # Not yet evaluated
        self.accuracy = 0.0
        self.loss = np.inf

    @classmethod
    def from_network(cls,
                     weights: List[np.ndarray],
                     biases: List[np.ndarray],
                     architecture: List[int]) -> 'Chromosome':
        """
        Encode a neural network's weights and biases into a chromosome.

        The encoding flattens all parameters into a single 1D array:
            genes = [W1.flat, b1.flat, W2.flat, b2.flat, ...]

        Parameters
        ----------
        weights : list of np.ndarray
            Weight matrices for each layer.
        biases : list of np.ndarray
            Bias vectors for each layer.
        architecture : list of int
            Layer sizes.

        Returns
        -------
        Chromosome
            A new chromosome encoding the given network.
        """
        gene_parts = []
        for w, b in zip(weights, biases):
            gene_parts.append(w.flatten())
            gene_parts.append(b.flatten())
        genes = np.concatenate(gene_parts)
        return cls(genes, architecture)

    def decode(self) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Decode this chromosome back into weight matrices and bias vectors.

        The flat gene array is sliced according to the architecture:
            For layer i:  W_i has shape (arch[i], arch[i+1])
                          b_i has shape (arch[i+1],)

        Returns
        -------
        weights : list of np.ndarray
        biases : list of np.ndarray
        """
        weights = []
        biases = []
        offset = 0

        for i in range(len(self.architecture) - 1):
            in_size = self.architecture[i]
            out_size = self.architecture[i + 1]

            # Extract weight matrix
            w_size = in_size * out_size
            w = self.genes[offset:offset + w_size].reshape(in_size, out_size)
            offset += w_size

            # Extract bias vector
            b = self.genes[offset:offset + out_size]
            offset += out_size

            weights.append(w)
            biases.append(b)

        return weights, biases

    @classmethod
    def random(cls,
               architecture: List[int],
               init_scale: str = 'he') -> 'Chromosome':
        """
        Create a randomly initialized chromosome.

        Initialization Methods
        ----------------------
        'he':      std = sqrt(2 / fan_in)  — good for ReLU networks
        'xavier':  std = sqrt(1 / fan_in)  — good for tanh/sigmoid
        'uniform': values in [-0.5, 0.5]   — simple uniform
        'small':   std = 0.01              — very small random

        Using proper initialization is crucial for the GA because
        it ensures the initial population starts in a reasonable
        region of weight space, rather than with huge or tiny values.
        """
        gene_parts = []

        for i in range(len(architecture) - 1):
            fan_in = architecture[i]
            fan_out = architecture[i + 1]

            if init_scale == 'he':
                std = np.sqrt(2.0 / fan_in)
            elif init_scale == 'xavier':
                std = np.sqrt(1.0 / fan_in)
            elif init_scale == 'small':
                std = 0.01
            else:  # uniform
                w = np.random.uniform(-0.5, 0.5, size=fan_in * fan_out)
                b = np.zeros(fan_out)
                gene_parts.extend([w, b])
                continue

            w = np.random.randn(fan_in * fan_out).astype(np.float32) * std
            b = np.zeros(fan_out, dtype=np.float32)
            gene_parts.extend([w, b])

        genes = np.concatenate(gene_parts)
        return cls(genes, architecture)

    def copy(self) -> 'Chromosome':
        """Create a deep copy of this chromosome."""
        new = Chromosome(self.genes.copy(), list(self.architecture))
        new.fitness = self.fitness
        new.accuracy = self.accuracy
        new.loss = self.loss
        return new

    @staticmethod
    def compute_chromosome_size(architecture: List[int]) -> int:
        """
        Compute the total number of genes for a given architecture.

        total = Σ (arch[i] × arch[i+1] + arch[i+1])
        """
        total = 0
        for i in range(len(architecture) - 1):
            total += architecture[i] * architecture[i + 1]  # weights
            total += architecture[i + 1]                     # biases
        return total

    def __len__(self) -> int:
        return len(self.genes)

    def __repr__(self) -> str:
        return (f"Chromosome(genes={len(self.genes)}, "
                f"fitness={self.fitness:.4f}, "
                f"accuracy={self.accuracy:.2%})")
