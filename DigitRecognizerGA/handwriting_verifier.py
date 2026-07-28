"""
handwriting_verifier.py — Handwriting Identity Verification
=============================================================

Manages handwriting enrollment and verification using neural network
hidden layer features as a "writing style fingerprint."

How it works:
    1. ENROLLMENT: User draws digits → extract feature vectors from
       the NN's hidden layers → store as a profile
    2. VERIFICATION: New drawing → extract features → compare against
       enrolled profile using similarity metrics

The hidden layers capture *style* beyond digit class — stroke width,
slant, curvature, proportions — making them useful for writer identity.

Profile Storage:
    Profiles are saved as .npz files containing:
    - Feature vectors per digit class
    - Metadata (enrollment date, sample counts)
"""

import os
import time
import numpy as np
from typing import Dict, List, Optional, Tuple

from feature_extractor import compare_to_profile, combined_similarity


class HandwritingProfile:
    """
    Stores a single writer's handwriting profile.

    The profile contains feature vectors extracted from the neural
    network's hidden layers for each digit the writer has enrolled.

    Attributes
    ----------
    name : str
        Profile name / writer identifier.
    features : dict
        {digit: [feature_vector, ...]} — per-digit feature vectors.
    created_at : float
        Timestamp when the profile was created.
    """

    def __init__(self, name: str):
        self.name = name
        self.features: Dict[int, List[np.ndarray]] = {i: [] for i in range(47)}
        self.created_at = time.time()

    def add_sample(self, digit: int, feature_vector: np.ndarray) -> None:
        """Add a handwriting sample for a specific digit."""
        if 0 <= digit <= 46:
            self.features[digit].append(feature_vector.copy())

    def get_all_features(self) -> List[np.ndarray]:
        """Return all feature vectors across all digits."""
        all_features = []
        for digit in range(47):
            all_features.extend(self.features[digit])
        return all_features

    def get_digit_features(self, digit: int) -> List[np.ndarray]:
        """Return feature vectors for a specific digit."""
        return self.features.get(digit, [])

    def get_sample_count(self) -> int:
        """Total number of enrolled samples."""
        return sum(len(v) for v in self.features.values())

    def get_enrolled_digits(self) -> List[int]:
        """List of digits that have at least one enrolled sample."""
        return [d for d in range(47) if len(self.features[d]) > 0]

    def get_digit_counts(self) -> Dict[int, int]:
        """Return {digit: count} for all digits."""
        return {d: len(self.features[d]) for d in range(47)}

    def remove_digit_samples(self, digit: int) -> None:
        """Remove all samples for a specific digit."""
        if 0 <= digit <= 46:
            self.features[digit] = []

    def clear(self) -> None:
        """Remove all enrolled samples."""
        self.features = {i: [] for i in range(47)}


class HandwritingVerifier:
    """
    Manages handwriting profiles and verification.

    Parameters
    ----------
    profiles_dir : str
        Directory where profile .npz files are stored.
    similarity_threshold : float
        Minimum similarity score for a positive match.
    """

    def __init__(self,
                 profiles_dir: str = None,
                 similarity_threshold: float = 0.60):
        if profiles_dir is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            profiles_dir = os.path.join(script_dir, "profiles")

        self.profiles_dir = profiles_dir
        self.similarity_threshold = similarity_threshold
        self.profiles: Dict[str, HandwritingProfile] = {}

        # Create profiles directory if needed
        os.makedirs(self.profiles_dir, exist_ok=True)

        # Auto-load any existing profiles
        self._load_all_profiles()

    def create_profile(self, name: str) -> HandwritingProfile:
        """Create a new handwriting profile."""
        profile = HandwritingProfile(name)
        self.profiles[name] = profile
        return profile

    def get_profile(self, name: str) -> Optional[HandwritingProfile]:
        """Get a profile by name."""
        return self.profiles.get(name)

    def get_profile_names(self) -> List[str]:
        """Return list of all profile names."""
        return list(self.profiles.keys())

    def delete_profile(self, name: str) -> bool:
        """Delete a profile from memory and disk."""
        if name in self.profiles:
            del self.profiles[name]
            filepath = os.path.join(self.profiles_dir, f"{name}.npz")
            if os.path.exists(filepath):
                os.remove(filepath)
            return True
        return False

    def enroll_sample(self, profile_name: str, digit: int,
                      feature_vector: np.ndarray) -> bool:
        """
        Enroll a handwriting sample into a profile.

        Parameters
        ----------
        profile_name : str
        digit : int (0-9)
        feature_vector : np.ndarray
            Feature vector from neural_network.get_feature_vector()

        Returns
        -------
        bool : True if enrollment successful
        """
        profile = self.profiles.get(profile_name)
        if profile is None:
            profile = self.create_profile(profile_name)

        profile.add_sample(digit, feature_vector)
        return True

    def verify(self, feature_vector: np.ndarray,
               profile_name: str,
               digit: int = None) -> Tuple[bool, float, dict]:
        """
        Verify if a handwriting sample matches an enrolled profile.

        Parameters
        ----------
        feature_vector : np.ndarray
            Feature vector from the new handwriting sample.
        profile_name : str
            Name of the profile to compare against.
        digit : int, optional
            If provided, only compare against samples of this digit.
            If None, compare against all enrolled samples.

        Returns
        -------
        is_match : bool
        similarity_score : float
        details : dict
        """
        profile = self.profiles.get(profile_name)
        if profile is None:
            return False, 0.0, {'error': f'Profile "{profile_name}" not found'}

        if digit is not None:
            profile_features = profile.get_digit_features(digit)
        else:
            profile_features = profile.get_all_features()

        if not profile_features:
            return False, 0.0, {'error': 'No enrolled samples to compare against'}

        return compare_to_profile(
            feature_vector,
            profile_features,
            threshold=self.similarity_threshold
        )

    def verify_against_all(self, feature_vector: np.ndarray,
                           digit: int = None) -> List[Tuple[str, bool, float, dict]]:
        """
        Verify a sample against all enrolled profiles.

        Returns list of (profile_name, is_match, score, details)
        sorted by score descending.
        """
        results = []
        for name, profile in self.profiles.items():
            is_match, score, details = self.verify(
                feature_vector, name, digit)
            results.append((name, is_match, score, details))

        results.sort(key=lambda x: x[2], reverse=True)
        return results

    def save_profile(self, name: str) -> bool:
        """
        Save a profile to a .npz file.

        File structure:
            - meta_name: profile name
            - meta_created_at: creation timestamp
            - digit_X_Y: feature vector Y for digit X
        """
        profile = self.profiles.get(name)
        if profile is None:
            return False

        save_dict = {
            'meta_name': np.array(name),
            'meta_created_at': np.array(profile.created_at),
        }

        for digit in range(47):
            features = profile.features[digit]
            save_dict[f'digit_{digit}_count'] = np.array(len(features))
            for j, fv in enumerate(features):
                save_dict[f'digit_{digit}_{j}'] = fv

        filepath = os.path.join(self.profiles_dir, f"{name}")
        np.savez(filepath, **save_dict)
        print(f"[OK] Profile '{name}' saved ({profile.get_sample_count()} samples)")
        return True

    def load_profile(self, filepath: str) -> Optional[str]:
        """
        Load a profile from a .npz file.

        Returns the profile name, or None on failure.
        """
        try:
            if not os.path.exists(filepath):
                if os.path.exists(filepath + '.npz'):
                    filepath = filepath + '.npz'
                else:
                    return None

            data = np.load(filepath, allow_pickle=True)

            name = str(data['meta_name'])
            profile = HandwritingProfile(name)

            if 'meta_created_at' in data:
                profile.created_at = float(data['meta_created_at'])

            for digit in range(47):
                count_key = f'digit_{digit}_count'
                if count_key in data:
                    count = int(data[count_key])
                    for j in range(count):
                        fv_key = f'digit_{digit}_{j}'
                        if fv_key in data:
                            profile.features[digit].append(data[fv_key])

            self.profiles[name] = profile
            total = profile.get_sample_count()
            print(f"[OK] Profile '{name}' loaded ({total} samples)")
            return name

        except Exception as e:
            print(f"[!] Failed to load profile from {filepath}: {e}")
            return None

    def _load_all_profiles(self) -> None:
        """Load all profiles from the profiles directory."""
        if not os.path.isdir(self.profiles_dir):
            return

        for filename in os.listdir(self.profiles_dir):
            if filename.endswith('.npz'):
                filepath = os.path.join(self.profiles_dir, filename)
                self.load_profile(filepath)

    def save_all_profiles(self) -> None:
        """Save all profiles to disk."""
        for name in self.profiles:
            self.save_profile(name)
