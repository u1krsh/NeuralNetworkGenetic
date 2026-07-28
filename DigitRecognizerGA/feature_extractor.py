"""
feature_extractor.py — Feature Similarity Metrics
====================================================

Provides mathematical tools for comparing handwriting style features
extracted from the neural network's hidden layers.

Key Metrics:
    - Cosine Similarity:  measures angle between feature vectors
    - Euclidean Distance: measures absolute distance in feature space
    - Combined Score:     weighted combination for robust comparison
"""

import numpy as np
from typing import Tuple


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Compute cosine similarity between two feature vectors.

    cos_sim(A, B) = (A · B) / (‖A‖ × ‖B‖)

    Range: [-1, 1] where 1 = identical direction, 0 = orthogonal

    This is preferred over Euclidean distance for high-dimensional
    feature vectors because it's invariant to magnitude — it only
    measures the angle, making it robust to intensity differences
    in handwriting (e.g., lighter vs darker strokes).
    """
    dot_product = np.dot(vec_a, vec_b)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)

    if norm_a < 1e-10 or norm_b < 1e-10:
        return 0.0

    return float(dot_product / (norm_a * norm_b))


def euclidean_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Compute Euclidean distance between two feature vectors.

    d(A, B) = ‖A - B‖₂ = √(Σ(aᵢ - bᵢ)²)

    Lower distance = more similar.
    """
    return float(np.linalg.norm(vec_a - vec_b))


def normalized_euclidean_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Convert Euclidean distance to a similarity score in [0, 1].

    similarity = 1 / (1 + distance)

    This transforms distance into similarity so it can be combined
    with cosine similarity consistently (both in [0, 1]).
    """
    dist = euclidean_distance(vec_a, vec_b)
    return float(1.0 / (1.0 + dist))


def combined_similarity(vec_a: np.ndarray, vec_b: np.ndarray,
                        cosine_weight: float = 0.7,
                        euclidean_weight: float = 0.3) -> Tuple[float, float, float]:
    """
    Compute a weighted combination of similarity metrics.

    combined = w_cos × cos_sim + w_euc × euc_sim

    Parameters
    ----------
    vec_a, vec_b : np.ndarray
        Feature vectors to compare.
    cosine_weight : float
        Weight for cosine similarity (default: 0.7).
    euclidean_weight : float
        Weight for normalized Euclidean similarity (default: 0.3).

    Returns
    -------
    combined_score : float
        Weighted similarity in [0, 1].
    cos_sim : float
        Cosine similarity component.
    euc_sim : float
        Normalized Euclidean similarity component.
    """
    cos_sim = cosine_similarity(vec_a, vec_b)
    # Clamp cosine to [0,1] for combining (negative = very different)
    cos_sim_clamped = max(0.0, cos_sim)

    euc_sim = normalized_euclidean_similarity(vec_a, vec_b)

    combined = cosine_weight * cos_sim_clamped + euclidean_weight * euc_sim
    return combined, cos_sim, euc_sim


def compare_to_profile(feature_vector: np.ndarray,
                       profile_vectors: list,
                       threshold: float = 0.65) -> Tuple[bool, float, dict]:
    """
    Compare a feature vector against a set of enrolled profile vectors.

    Computes similarity against each enrolled sample and uses the
    average of top-k scores to make a robust decision.

    Parameters
    ----------
    feature_vector : np.ndarray
        Feature vector from the new handwriting sample.
    profile_vectors : list of np.ndarray
        Enrolled feature vectors from the known writer.
    threshold : float
        Similarity threshold for a positive match.

    Returns
    -------
    is_match : bool
        True if similarity exceeds threshold.
    avg_score : float
        Average combined similarity score.
    details : dict
        Per-sample scores and breakdown.
    """
    if not profile_vectors:
        return False, 0.0, {'error': 'No profile vectors enrolled'}

    scores = []
    for pv in profile_vectors:
        combined, cos_sim, euc_sim = combined_similarity(feature_vector, pv)
        scores.append({
            'combined': combined,
            'cosine': cos_sim,
            'euclidean': euc_sim,
        })

    # Use average of all scores
    avg_combined = np.mean([s['combined'] for s in scores])
    avg_cosine = np.mean([s['cosine'] for s in scores])
    avg_euclidean = np.mean([s['euclidean'] for s in scores])

    # Also compute top-k (best 60%) for robustness
    sorted_scores = sorted(scores, key=lambda s: s['combined'], reverse=True)
    top_k = max(1, int(len(sorted_scores) * 0.6))
    top_k_avg = np.mean([s['combined'] for s in sorted_scores[:top_k]])

    is_match = top_k_avg >= threshold

    details = {
        'avg_combined': float(avg_combined),
        'avg_cosine': float(avg_cosine),
        'avg_euclidean': float(avg_euclidean),
        'top_k_avg': float(top_k_avg),
        'top_k': top_k,
        'num_samples': len(profile_vectors),
        'per_sample_scores': scores,
        'threshold': threshold,
    }

    return is_match, float(top_k_avg), details
