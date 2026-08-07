"""
neural_network.py — From-Scratch Neural Network
=================================================

A fully-connected feedforward neural network implemented entirely in NumPy.
No ML frameworks are used for any computation.

Architecture (default):
    784 (input) → 128 (ReLU) → 64 (ReLU) → 10 (Softmax)

Mathematics
-----------
For each layer l:
    z_l = x @ W_l + b_l          (linear transformation)
    a_l = activation(z_l)         (non-linear activation)

Where:
    W_l ∈ ℝ^(in × out)           weight matrix
    b_l ∈ ℝ^(out,)               bias vector
    x   ∈ ℝ^(batch × in)         input matrix

Activations:
    ReLU(x)    = max(0, x)
    Softmax(x) = exp(x - max(x)) / Σ exp(x - max(x))   (numerically stable)

Loss:
    Cross-Entropy = -Σ y_true · log(y_pred + ε)

This network does NOT implement backpropagation.
Its weights are evolved using a Genetic Algorithm.
"""

import numpy as np
from typing import List, Tuple, Optional


class NeuralNetwork:
    """
    Feedforward neural network with configurable architecture.

    Parameters
    ----------
    architecture : list of int
        Layer sizes including input and output.
        Example: [784, 128, 64, 10]
    weights : list of np.ndarray, optional
        Pre-loaded weight matrices. If None, weights are initialized randomly.
    biases : list of np.ndarray, optional
        Pre-loaded bias vectors. If None, biases are initialized to zeros.
    """

    def __init__(self,
                 architecture: List[int],
                 weights: Optional[List[np.ndarray]] = None,
                 biases: Optional[List[np.ndarray]] = None):
        self.architecture = architecture
        self.num_layers = len(architecture) - 1  # Number of weight layers

        if weights is not None and biases is not None:
            self.weights = weights
            self.biases = biases
        else:
            self.weights, self.biases = self._initialize_weights()

    def _initialize_weights(self) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Initialize weights using He initialization and biases to zero.

        He Initialization (suitable for ReLU):
            W ~ N(0, sqrt(2 / fan_in))

        This gives neurons a reasonable starting scale, which helps
        the Genetic Algorithm start from a better initial population.
        """
        weights = []
        biases = []

        for i in range(self.num_layers):
            fan_in = self.architecture[i]
            fan_out = self.architecture[i + 1]

            # He initialization: std = sqrt(2 / fan_in)
            std = np.sqrt(2.0 / fan_in)
            w = np.random.randn(fan_in, fan_out) * std
            b = np.zeros(fan_out)

            weights.append(w)
            biases.append(b)

        return weights, biases

    # ──────────────────────────────────────────
    # Activation Functions
    # ──────────────────────────────────────────

    @staticmethod
    def relu(x: np.ndarray) -> np.ndarray:
        """
        Rectified Linear Unit activation.

        ReLU(x) = max(0, x)

        Properties:
        - Non-linear (allows network to learn complex patterns)
        - Computationally efficient
        - Helps mitigate vanishing gradient problem (though we don't use gradients)
        - Sparse activation (many neurons output 0)
        """
        return np.maximum(0, x)

    @staticmethod
    def softmax(x: np.ndarray) -> np.ndarray:
        """
        Numerically stable softmax activation.

        Softmax(x_i) = exp(x_i - max(x)) / Σ_j exp(x_j - max(x))

        The max subtraction prevents overflow in exp() while maintaining
        the same output distribution (since exp(a-c)/Σexp(b-c) = exp(a)/Σexp(b)).

        Output: probability distribution over classes (sums to 1).
        """
        # Subtract max for numerical stability (per sample in batch)
        shifted = x - np.max(x, axis=1, keepdims=True)
        exp_x = np.exp(shifted)
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    # ──────────────────────────────────────────
    # Forward Propagation
    # ──────────────────────────────────────────

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Perform forward propagation through the entire network.

        For each hidden layer:
            z = X @ W + b       (linear)
            a = ReLU(z)         (activation)

        For the output layer:
            z = X @ W + b       (linear)
            a = Softmax(z)      (probability distribution)

        Parameters
        ----------
        X : np.ndarray, shape (batch_size, input_size)
            Input data (e.g., flattened MNIST images).

        Returns
        -------
        np.ndarray, shape (batch_size, num_classes)
            Predicted class probabilities.
        """
        activation = X

        for i in range(self.num_layers):
            # Linear transformation: z = a @ W + b
            z = activation @ self.weights[i] + self.biases[i]

            if i < self.num_layers - 1:
                # Hidden layers use ReLU
                activation = self.relu(z)
            else:
                # Output layer uses Softmax
                activation = self.softmax(z)

        return activation

    # ──────────────────────────────────────────
    # Loss Function
    # ──────────────────────────────────────────

    @staticmethod
    def cross_entropy_loss(y_pred: np.ndarray,
                           y_true: np.ndarray,
                           epsilon: float = 1e-12) -> float:
        """
        Compute categorical cross-entropy loss.

        L = -1/N Σ_i Σ_c y_true[i,c] · log(y_pred[i,c] + ε)

        Where:
            N = number of samples
            C = number of classes
            ε = small constant to prevent log(0)

        This loss measures how well the predicted probability distribution
        matches the true distribution. Lower is better.

        Parameters
        ----------
        y_pred : np.ndarray, shape (N, C)
            Predicted probabilities from softmax.
        y_true : np.ndarray, shape (N, C)
            One-hot encoded true labels.
        epsilon : float
            Small value added to prevent log(0).

        Returns
        -------
        float
            Average cross-entropy loss over all samples.
        """
        # Clip predictions to avoid log(0)
        y_pred_clipped = np.clip(y_pred, epsilon, 1.0 - epsilon)

        # Cross-entropy: -Σ y_true * log(y_pred)
        loss = -np.sum(y_true * np.log(y_pred_clipped)) / y_pred.shape[0]
        return float(loss)

    # ──────────────────────────────────────────
    # Accuracy
    # ──────────────────────────────────────────

    @staticmethod
    def accuracy(y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """
        Compute classification accuracy.

        Accuracy = (number of correct predictions) / (total predictions)

        The predicted class is the argmax of the softmax output.
        The true class is the argmax of the one-hot encoded label.

        Parameters
        ----------
        y_pred : np.ndarray, shape (N, C)
            Predicted probabilities.
        y_true : np.ndarray, shape (N, C)
            One-hot encoded true labels.

        Returns
        -------
        float
            Accuracy in range [0, 1].
        """
        pred_classes = np.argmax(y_pred, axis=1)
        true_classes = np.argmax(y_true, axis=1)
        return float(np.mean(pred_classes == true_classes))

    # ──────────────────────────────────────────
    # Prediction
    # ──────────────────────────────────────────

    def predict(self, X: np.ndarray) -> Tuple[int, float, np.ndarray]:
        """
        Make a prediction for a single input sample.

        Parameters
        ----------
        X : np.ndarray, shape (784,) or (1, 784)
            Single input image (flattened).

        Returns
        -------
        predicted_class : int
            The digit (0–9) with highest probability.
        confidence : float
            The probability of the predicted class.
        probabilities : np.ndarray, shape (10,)
            Full probability distribution over all 10 digits.
        """
        # Ensure input is 2D: (1, 784)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        probabilities = self.forward(X)[0]  # shape: (10,)
        predicted_class = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_class])

        return predicted_class, confidence, probabilities

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        """
        Predict classes for a batch of inputs.

        Parameters
        ----------
        X : np.ndarray, shape (N, 784)

        Returns
        -------
        np.ndarray, shape (N,)
            Predicted class labels.
        """
        probs = self.forward(X)
        return np.argmax(probs, axis=1)

    def predict_with_tta(self, augmented_inputs: list) -> Tuple[int, float, np.ndarray]:
        """
        Make a prediction using Test-Time Augmentation (TTA) ensemble.

        This method dramatically improves prediction accuracy by:
        1. Taking multiple augmented versions of the same input
        2. Running forward pass on ALL versions simultaneously
        3. Averaging the softmax probability distributions
        4. Returning the ensemble-averaged prediction

        The intuition: different augmentations may cause the network to
        "see" different aspects of the digit, and by averaging we get a
        much more robust probability estimate. Small perturbations that
        would cause a single-pass misclassification are smoothed out.

        Typically improves accuracy by 2-5% over single-pass prediction.

        Parameters
        ----------
        augmented_inputs : list of np.ndarray
            List of preprocessed, flattened images (each shape (784,)).
            The first element should be the original (unaugmented) image.

        Returns
        -------
        predicted_class : int
            The class with highest averaged probability.
        confidence : float
            The averaged probability of the predicted class.
        probabilities : np.ndarray, shape (num_classes,)
            Averaged probability distribution over all classes.
        """
        if not augmented_inputs:
            num_classes = self.architecture[-1]
            return 0, 0.0, np.zeros(num_classes, dtype=np.float32)

        # Stack all augmented inputs into a single batch
        batch = np.array(augmented_inputs)
        if batch.ndim == 1:
            batch = batch.reshape(1, -1)

        # Forward pass on entire batch at once (efficient!)
        all_probabilities = self.forward(batch)  # shape: (N, num_classes)

        # Average the softmax probabilities across all augmentations
        # This is the key TTA step — averaging softmax outputs
        avg_probabilities = np.mean(all_probabilities, axis=0)

        # Renormalize to ensure it sums to 1.0 (should be close already)
        prob_sum = np.sum(avg_probabilities)
        if prob_sum > 0:
            avg_probabilities = avg_probabilities / prob_sum

        predicted_class = int(np.argmax(avg_probabilities))
        confidence = float(avg_probabilities[predicted_class])

        return predicted_class, confidence, avg_probabilities


    def forward_with_intermediates(self, X: np.ndarray) -> list:
        """
        Perform forward propagation and return ALL intermediate activations.

        This is used for handwriting verification: hidden layer activations
        capture *style* features (stroke patterns, slant, thickness) that
        differ between writers even when they draw the same digit.

        Parameters
        ----------
        X : np.ndarray, shape (batch_size, input_size)

        Returns
        -------
        list of np.ndarray
            Activations from each layer (including input and output).
        """
        if X.ndim == 1:
            X = X.reshape(1, -1)

        activations = [X]
        activation = X

        for i in range(self.num_layers):
            z = activation @ self.weights[i] + self.biases[i]
            if i < self.num_layers - 1:
                activation = self.relu(z)
            else:
                activation = self.softmax(z)
            activations.append(activation)

        return activations

    def get_feature_vector(self, X: np.ndarray) -> np.ndarray:
        """
        Extract a style feature vector from the hidden layers.

        Concatenates all hidden layer activations (excluding input and output)
        into a single feature vector. This captures the network's internal
        representation of the writing style.

        Parameters
        ----------
        X : np.ndarray, shape (784,) or (1, 784)

        Returns
        -------
        np.ndarray, shape (sum of hidden layer sizes,)
            e.g. for [784, 128, 64, 10] → shape (192,) from layers 128+64
        """
        activations = self.forward_with_intermediates(X)
        # Skip input (index 0) and output (index -1), keep hidden layers
        hidden_activations = activations[1:-1]
        feature_parts = [a.flatten() for a in hidden_activations]
        if feature_parts:
            return np.concatenate(feature_parts)
        return np.array([], dtype=np.float32)

    # ──────────────────────────────────────────
    # Evaluation
    # ──────────────────────────────────────────

    def evaluate(self,
                 X: np.ndarray,
                 y_onehot: np.ndarray) -> Tuple[float, float]:
        """
        Evaluate the network on a dataset.

        Returns
        -------
        accuracy : float
        loss : float
        """
        y_pred = self.forward(X)
        acc = self.accuracy(y_pred, y_onehot)
        loss = self.cross_entropy_loss(y_pred, y_onehot)
        return acc, loss

    def get_total_params(self) -> int:
        """Return the total number of trainable parameters."""
        total = 0
        for w, b in zip(self.weights, self.biases):
            total += w.size + b.size
        return total

    def __repr__(self) -> str:
        arch_str = " -> ".join(str(s) for s in self.architecture)
        return f"NeuralNetwork({arch_str}, params={self.get_total_params():,})"
